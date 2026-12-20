"""Run the Temporal recommender agent.

    # everything in one process: local Temporal dev server + worker + chat
    python -m two_tower.agent dev

    # production shape: a Temporal cluster, N workers, any number of clients
    python -m two_tower.agent worker                 # TEMPORAL_ADDRESS (default localhost:7233)
    python -m two_tower.agent chat [--id my-convo]   # resumes the conversation if it exists
    python -m two_tower.agent chat --id my-convo -m "find me remote SRE jobs"

Claude credentials: ``ant auth login`` or ``ANTHROPIC_API_KEY`` on the worker.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import os
import uuid

from temporalio.client import Client, WorkflowHandle
from temporalio.common import WorkflowIDConflictPolicy
from temporalio.worker import Worker

from .workflow import TASK_QUEUE, RecommenderAgent


def _worker(client: Client) -> Worker:
    from .activities import call_claude, list_tools, run_tool, toolbox

    toolbox()  # load models before taking work
    return Worker(client, task_queue=TASK_QUEUE, workflows=[RecommenderAgent],
                  activities=[call_claude, list_tools, run_tool],
                  activity_executor=concurrent.futures.ThreadPoolExecutor(max_workers=8))


async def _handle(client: Client, workflow_id: str) -> WorkflowHandle:
    return await client.start_workflow(
        RecommenderAgent.run, id=workflow_id, task_queue=TASK_QUEUE,
        id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING)


async def _repl(client: Client, workflow_id: str, message: str | None) -> None:
    handle = await _handle(client, workflow_id)
    if message:
        print(await handle.execute_update(RecommenderAgent.chat, message))
        return
    print(f"conversation {workflow_id}  (Ctrl-D to leave; it stays resumable with --id {workflow_id})")
    loop = asyncio.get_running_loop()
    while True:
        try:
            text = await loop.run_in_executor(None, input, "\nyou> ")
        except EOFError:
            break
        if text.strip():
            print("\nagent> " + await handle.execute_update(RecommenderAgent.chat, text))
    usage = await handle.query(RecommenderAgent.usage)
    print(f"\ntokens so far: {usage}")


async def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m two_tower.agent", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("worker")
    for name in ("chat", "dev"):
        p = sub.add_parser(name)
        p.add_argument("--id", default=None, help="Conversation (workflow) id; reuse it to resume.")
        p.add_argument("-m", "--message", default=None, help="Send one message and exit.")
    args = ap.parse_args()
    address = os.environ.get("TEMPORAL_ADDRESS", "localhost:7233")
    namespace = os.environ.get("TEMPORAL_NAMESPACE", "default")

    if args.cmd == "worker":
        client = await Client.connect(address, namespace=namespace)
        print(f"worker on {address}, task queue {TASK_QUEUE!r}")
        await _worker(client).run()
    elif args.cmd == "chat":
        client = await Client.connect(address, namespace=namespace)
        await _repl(client, args.id or f"agent-{uuid.uuid4().hex[:8]}", args.message)
    else:
        from temporalio.testing import WorkflowEnvironment

        async with await WorkflowEnvironment.start_local() as env:
            async with _worker(env.client):
                await _repl(env.client, args.id or f"agent-{uuid.uuid4().hex[:8]}", args.message)


if __name__ == "__main__":
    asyncio.run(main())
