"""Tests for the Temporal + Claude agent (no real API calls are made)."""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("temporalio")
anthropic = pytest.importorskip("anthropic")

from temporalio import activity  # noqa: E402
from temporalio.exceptions import ApplicationError  # noqa: E402
from temporalio.testing import ActivityEnvironment  # noqa: E402

from two_tower import Recommender, RecommenderConfig  # noqa: E402

CFG = RecommenderConfig(epochs=15, batch_size=16, lr=1e-2, embed_dim=16, hidden_dim=32, out_dim=16)


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    """Tiny jobs + helpdesk + movies models saved where the Toolbox looks for them."""
    root = tmp_path_factory.mktemp("models")
    jobs = {f"J{n}": {"title": t, "company": "Co", "location": loc, "seniority": "senior", "skills": s}
            for n, (t, loc, s) in enumerate([("SRE", "Remote", ["kubernetes", "go"]), ("Data Engineer", "Berlin", ["spark", "sql"]),
                                             ("iOS Engineer", "London", ["swift", "ios"]), ("Platform Engineer", "Berlin", ["kubernetes", "terraform"])])}
    cands, pairs = {}, []
    for n in range(24):
        j = f"J{n % 4}"
        cands[f"C{n}"] = {"headline": jobs[j]["title"], "skills": jobs[j]["skills"], "location": jobs[j]["location"]}
        pairs.append((f"C{n}", j))
    Recommender(CFG, device="cpu").fit(cands, jobs, pairs, verbose=False).save(root / "jobs")

    arts = {"A1": {"title": "Duplicate charges and refunds", "category": "billing", "body": "Refunds in 3-5 days."},
            "A2": {"title": "Reset your password", "category": "account", "body": "Use Forgot password."}}
    tickets = {f"T{n}": t for n, t in enumerate(["charged twice", "double payment", "cant log in", "forgot password"] * 6)}
    tp = [(t, "A1" if any(w in q for w in ("charged", "payment")) else "A2") for t, q in tickets.items()]
    Recommender(CFG, device="cpu").fit(tickets, arts, tp, verbose=False).save(root / "helpdesk")

    movies = {m: {"movie_id": m, "title": t, "genres": g, "decade": "2010s", "_year": 2014}
              for m, t, g in [("m1", "Inception", ["Sci-Fi"]), ("m2", "Interstellar", ["Sci-Fi"]),
                              ("m3", "Superbad", ["Comedy"]), ("m4", "The Hangover", ["Comedy"])]}
    from two_tower.history import history_record
    mq = {f"u{n}": history_record([a], movies, ["genres", "decade"]) for n, a in enumerate(["m1", "m3"] * 8)}
    mp = [(u, "m2" if r["liked_ids"] == ["m1"] else "m4") for u, r in mq.items()]
    Recommender(RecommenderConfig(**{**CFG.__dict__, "history_field": "liked_ids"}), device="cpu").fit(
        mq, movies, mp, verbose=False).save(root / "movies")
    (root / "movies" / "trend.json").write_text(json.dumps({"weight": 0.0, "as_of": "2020-01-01", "trend": {}}))
    return root


@pytest.fixture
def toolbox(models_dir, monkeypatch):
    monkeypatch.setenv("TT_MODELS_DIR", str(models_dir))
    from two_tower.agent.tools import Toolbox

    return Toolbox()


def test_toolbox_registers_available_domains(toolbox):
    names = [t["name"] for t in toolbox.specs]
    assert names == ["search_jobs", "find_candidates_for_job", "recommend_movies", "search_help_center"]
    for t in toolbox.specs:
        assert t["input_schema"]["additionalProperties"] is False and t["description"]


def test_tools_return_results_and_validate(toolbox):
    r = toolbox.run("search_jobs", {"headline": "SRE", "skills": ["kubernetes"], "filter_location": "Remote", "k": 2})
    out = json.loads(r["content"])
    assert not r["is_error"] and all(j["location"] == "Remote" for j in out["results"])
    assert toolbox.run("search_jobs", {"headline": ""})["is_error"]
    assert toolbox.run("search_jobs", {"headline": "x", "k": 99})["is_error"]
    assert toolbox.run("nope", {})["is_error"]
    assert toolbox.run("find_candidates_for_job", {"job_id": "J999"})["is_error"]

    mv = json.loads(toolbox.run("recommend_movies", {"liked_titles": ["Inceptoin", "Nonexistent Film"], "k": 2})["content"])
    assert mv["based_on"] == ["Inception"] and mv["unmatched_titles"] == ["Nonexistent Film"]
    assert "Inception" not in [m["title"] for m in mv["results"]]

    hd = json.loads(toolbox.run("search_help_center", {"question": "I was charged twice", "k": 1})["content"])
    assert hd["articles"][0]["article_id"] == "A1"


class _FakeMessages:
    def __init__(self, behaviour):
        self.behaviour, self.kwargs = behaviour, None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        return SimpleNamespace(to_dict=lambda: {"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
                                                "model": kwargs["model"], "usage": {"input_tokens": 3, "output_tokens": 1}})


def _fake_client(monkeypatch, behaviour):
    from two_tower.agent import activities

    msgs = _FakeMessages(behaviour)
    monkeypatch.setattr(activities, "_client", lambda: SimpleNamespace(beta=SimpleNamespace(messages=msgs)))
    return msgs


def test_call_claude_request_shape(monkeypatch):
    from two_tower.agent.activities import call_claude

    msgs = _fake_client(monkeypatch, None)
    tools = [{"name": "t", "description": "d", "input_schema": {"type": "object", "properties": {}}}]
    out = asyncio.run(ActivityEnvironment().run(call_claude, [{"role": "user", "content": "hello"}], tools))
    assert out["stop_reason"] == "end_turn" and out["content"][0]["text"] == "hi"
    kw = msgs.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["tools"] == tools
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert kw["cache_control"] == {"type": "ephemeral"} and kw["output_config"]["effort"]
    assert "thinking" not in kw and "temperature" not in kw  # adaptive by default; sampling params are rejected


def test_call_claude_bad_request_is_not_retried(monkeypatch):
    from two_tower.agent.activities import call_claude

    req = SimpleNamespace(method="POST", url="https://api.anthropic.com/v1/messages", headers={})
    err = anthropic.BadRequestError("bad", response=SimpleNamespace(status_code=400, headers={}, request=req), body=None)
    _fake_client(monkeypatch, err)
    with pytest.raises(ApplicationError) as e:
        asyncio.run(ActivityEnvironment().run(call_claude, [{"role": "user", "content": "x"}], []))
    assert e.value.non_retryable


# --------------------------------------------------------------------------- workflow
SPECS = [{"name": "search_help_center", "description": "d", "input_schema": {"type": "object", "properties": {}}}]
CALLS: list = []


@activity.defn(name="list_tools")
def fake_list_tools() -> list[dict]:
    return SPECS


@activity.defn(name="call_claude")
async def fake_claude(messages: list[dict], tools: list[dict]) -> dict:
    """Scripted model: asks for a tool on a new question, answers once it has the result."""
    last = messages[-1]["content"]
    if isinstance(last, str):
        return {"content": [{"type": "text", "text": "Let me check."},
                            {"type": "tool_use", "id": f"tu_{len(messages)}", "name": "search_help_center",
                             "input": {"question": last}}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5}}
    result = json.loads(last[0]["content"])
    return {"content": [{"type": "text", "text": f"See: {result['articles'][0]['title']}"}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 20, "output_tokens": 7}}


@activity.defn(name="run_tool")
def fake_run_tool(name: str, tool_input: dict) -> dict:
    CALLS.append((name, tool_input))
    return {"content": json.dumps({"articles": [{"title": "Duplicate charges and refunds"}]}), "is_error": False}


def test_workflow_agent_loop():
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker
    import concurrent.futures

    from two_tower.agent.workflow import TASK_QUEUE, RecommenderAgent

    async def scenario():
        try:
            env = await WorkflowEnvironment.start_time_skipping()
        except Exception as e:  # test server binary is downloaded on first use
            pytest.skip(f"Temporal test server unavailable: {e}")
        async with env:
            async with Worker(env.client, task_queue=TASK_QUEUE, workflows=[RecommenderAgent],
                              activities=[fake_list_tools, fake_claude, fake_run_tool],
                              activity_executor=concurrent.futures.ThreadPoolExecutor(2)):
                handle = await env.client.start_workflow(RecommenderAgent.run, id=f"t-{uuid.uuid4().hex[:6]}",
                                                         task_queue=TASK_QUEUE)
                reply = await handle.execute_update(RecommenderAgent.chat, "I got charged twice")
                assert reply == "See: Duplicate charges and refunds"
                assert CALLS[-1] == ("search_help_center", {"question": "I got charged twice"})
                reply2 = await handle.execute_update(RecommenderAgent.chat, "and again today")
                assert reply2.startswith("See:")
                with pytest.raises(Exception):
                    await handle.execute_update(RecommenderAgent.chat, "   ")  # rejected by the validator
                assert [t["role"] for t in await handle.query(RecommenderAgent.transcript)] == ["user", "assistant"] * 2
                assert (await handle.query(RecommenderAgent.usage))["output_tokens"] == 24
                await handle.signal(RecommenderAgent.close)
                final = await handle.result()
                # history: user, assistant(tool_use), user(tool_result), assistant(text) per turn
                roles = [m["role"] for m in final.messages]
                assert roles == ["user", "assistant", "user", "assistant"] * 2
                assert final.messages[2]["content"][0]["tool_use_id"] == final.messages[1]["content"][1]["id"]

    asyncio.run(scenario())
