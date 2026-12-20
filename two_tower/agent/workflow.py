"""The agent loop as a durable Temporal workflow.

One workflow execution = one conversation. Each user message is a workflow
*update* (``chat``) that returns the agent's reply, so callers get a normal
request/response while Temporal records every step:

    user text -> call_claude -> tool_use? -> run_tool (in parallel) -> call_claude -> ... -> reply

If a worker crashes mid-turn, another picks the workflow up and resumes from
the last completed activity: no repeated tool calls, no lost conversation.
Long chats roll over with continue-as-new, carrying the message history.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy

TASK_QUEUE = "recommender-agent"
MAX_STEPS = 12  # Claude calls per user message


@dataclass
class AgentState:
    messages: list[dict] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    tools: list[dict] | None = None
    usage: dict[str, int] = field(default_factory=dict)


CLAUDE_RETRY = RetryPolicy(initial_interval=timedelta(seconds=2), backoff_coefficient=2.0,
                           maximum_interval=timedelta(seconds=60), maximum_attempts=5)
TOOL_RETRY = RetryPolicy(initial_interval=timedelta(seconds=1), maximum_attempts=3)


@workflow.defn
class RecommenderAgent:
    def __init__(self) -> None:
        self.s = AgentState()
        self._lock = asyncio.Lock()  # one turn at a time, even if updates arrive together
        self._closed = False

    @workflow.run
    async def run(self, state: AgentState | None = None) -> AgentState:
        if state is not None:
            self.s = state
        if self.s.tools is None:
            self.s.tools = await workflow.execute_activity(
                "list_tools", start_to_close_timeout=timedelta(minutes=5), retry_policy=TOOL_RETRY)
        await workflow.wait_condition(lambda: self._closed or workflow.info().is_continue_as_new_suggested())
        await workflow.wait_condition(workflow.all_handlers_finished)
        if not self._closed:
            workflow.continue_as_new(self.s)
        return self.s

    @workflow.update
    async def chat(self, text: str) -> str:
        async with self._lock:
            await workflow.wait_condition(lambda: self.s.tools is not None)
            self.s.messages.append({"role": "user", "content": text})
            self.s.transcript.append({"role": "user", "text": text})
            reply = await self._turn()
            self.s.transcript.append({"role": "assistant", "text": reply})
            return reply

    @chat.validator
    def _validate_chat(self, text: str) -> None:
        if self._closed:
            raise ValueError("conversation is closed")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("message must be non-empty text")
        if len(text) > 20_000:
            raise ValueError("message too long")

    @workflow.signal
    def close(self) -> None:
        self._closed = True

    @workflow.query
    def transcript(self) -> list[dict]:
        return self.s.transcript

    @workflow.query
    def usage(self) -> dict[str, int]:
        return self.s.usage

    async def _turn(self) -> str:
        for _ in range(MAX_STEPS):
            resp: dict[str, Any] = await workflow.execute_activity(
                "call_claude", args=[self.s.messages, self.s.tools],
                start_to_close_timeout=timedelta(minutes=10), retry_policy=CLAUDE_RETRY)
            self._count(resp.get("usage") or {})
            # Append the full content unchanged: tool_use, thinking and fallback blocks must round-trip.
            self.s.messages.append({"role": "assistant", "content": resp["content"]})
            calls = [b for b in resp["content"] if b.get("type") == "tool_use"]
            if resp.get("stop_reason") == "refusal":
                return "Sorry, I can't help with that request."
            if resp.get("stop_reason") != "tool_use" or not calls:
                text = "\n".join(b["text"] for b in resp["content"] if b.get("type") == "text").strip()
                if resp.get("stop_reason") == "max_tokens":
                    text += "\n\n(Reply was cut off at the length limit.)"
                return text or "(no reply)"
            # Run every requested tool concurrently; answer them all in ONE user message.
            results = await asyncio.gather(*[
                workflow.execute_activity("run_tool", args=[c["name"], c.get("input") or {}],
                                          start_to_close_timeout=timedelta(minutes=2),
                                          heartbeat_timeout=timedelta(minutes=1), retry_policy=TOOL_RETRY)
                for c in calls])
            self.s.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": c["id"], "content": r["content"], "is_error": r["is_error"]}
                for c, r in zip(calls, results)]})
        return "I stopped after too many steps without finishing. Could you narrow the request?"

    def _count(self, usage: dict) -> None:
        for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            if isinstance(usage.get(key), int):
                self.s.usage[key] = self.s.usage.get(key, 0) + usage[key]
