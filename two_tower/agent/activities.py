"""Temporal activities: everything non-deterministic the agent does.

* ``call_claude``: one Messages API request (network, can fail, retried by Temporal).
* ``run_tool``: one recommender tool call (loads models once per worker process).

The workflow refers to these by name (``"call_claude"``, ``"run_tool"``) so the
workflow sandbox never imports torch or the Anthropic SDK.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import anthropic
from temporalio import activity
from temporalio.exceptions import ApplicationError

from .tools import Toolbox

MODEL = os.environ.get("TT_AGENT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("TT_AGENT_EFFORT", "medium")

SYSTEM = """You are a recommendations assistant with access to trained two-tower recommenders.

Domains you may have tools for (only the tools you are given exist):
- Jobs: a job board of 500 postings and 2,000 candidate profiles (fictional sample data).
- Movies: ~8,500 films people loved on MovieTweetings (real public data); results blend taste with what was trending at the data's cutoff date.
- Books: 10,000 popular Goodreads books (real public data).
- Help center: support articles for Ledgerly, a fictional invoicing app.

How to work:
- Use the tools for anything they cover; never invent jobs, candidates, movies, books or articles, and refer to results by their exact titles (and ids for jobs and candidates).
- If a request is ambiguous in a way that changes the results (no skills at all, no titles), ask one short question instead of guessing.
- Tool scores are relative ranking scores, not probabilities; don't present them as percentages.
- For support questions, answer from the returned articles' text only, and say which article you used; if none fits, say so and suggest contacting support.
- Be concise: a short lead sentence, then the picks with one line each on why they fit."""


@lru_cache(maxsize=1)
def toolbox() -> Toolbox:
    return Toolbox()


@lru_cache(maxsize=1)
def _client() -> anthropic.AsyncAnthropic:
    # Temporal owns retries (with backoff and visibility); keep SDK retries low.
    return anthropic.AsyncAnthropic(max_retries=1)


@activity.defn(name="list_tools")
def list_tools() -> list[dict]:
    """Tool specs for the domains whose models are present on this worker."""
    return toolbox().specs


@activity.defn(name="run_tool")
def run_tool(name: str, tool_input: dict) -> dict:
    """Run one tool; bad input comes back as ``is_error`` content, not an exception."""
    activity.heartbeat()
    return toolbox().run(name, tool_input)


@activity.defn(name="call_claude")
async def call_claude(messages: list[dict], tools: list[dict]) -> dict[str, Any]:
    """One Messages API turn. Returns the response as plain JSON for the workflow history."""
    try:
        resp = await _client().beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=tools,
            messages=messages,
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},  # caches tools + system + history prefix
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # on a policy decline, re-run on a fallback model in the same call
        )
    except (anthropic.BadRequestError, anthropic.AuthenticationError,
            anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
        # Retrying cannot fix these: fail the activity for good with a readable reason.
        raise ApplicationError(f"{type(e).__name__}: {e.message}", non_retryable=True) from e
    data = resp.to_dict()
    return {
        "content": data["content"],  # passed back verbatim next turn (thinking/fallback blocks included)
        "stop_reason": data.get("stop_reason"),
        "stop_details": data.get("stop_details"),
        "model": data.get("model"),
        "usage": data.get("usage"),
    }
