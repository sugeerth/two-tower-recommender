"""The agent's tools: thin, validated wrappers around trained recommenders.

Each domain whose model directory exists becomes a set of tools. Tool
results are compact JSON (ids, titles, the fields a person cares about,
scores) so they cost few tokens and Claude can cite them.

Model directories default to ``examples/<domain>/model`` and can be moved
with ``TT_MODELS_DIR=/path`` (expects ``<dir>/<domain>/``).
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..benchmark import TfidfScorer
from ..history import history_record
from ..recommender import Recommender

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("jobs", "movies", "helpdesk", "books")
_DIRS = {"jobs": "job_matching", "movies": "movies", "helpdesk": "helpdesk", "books": "books"}


def model_dir(domain: str) -> Path:
    base = os.environ.get("TT_MODELS_DIR")
    return Path(base) / domain if base else ROOT / "examples" / _DIRS[domain] / "model"


class ToolError(ValueError):
    """Bad tool input: reported back to Claude as an error result, never retried."""


def _int(value: Any, name: str, lo: int, hi: int, default: int) -> int:
    if value is None:
        return default
    if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
        raise ToolError(f"{name} must be an integer between {lo} and {hi}")
    return value


def _str(value: Any, name: str, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{name} must be a non-empty string")
    return value.strip()


def _job(m) -> dict:
    r = m.record
    return {"job_id": m.id, "title": r.get("title"), "company": r.get("company"), "location": r.get("location"),
            "seniority": r.get("seniority"), "skills": r.get("skills"), "score": round(m.score, 3)}


class Toolbox:
    """Loads whichever domain models exist and exposes them as Claude tools."""

    def __init__(self, domains: tuple[str, ...] = DOMAINS, device: str = "cpu") -> None:
        self.models: dict[str, Recommender] = {}
        for d in domains:
            if (model_dir(d) / "meta.json").exists():
                self.models[d] = Recommender.load(model_dir(d), device=device)
        self._extra: dict[str, Any] = {}
        if "movies" in self.models and (model_dir("movies") / "trend.json").exists():
            self._extra["movie_trend"] = json.loads((model_dir("movies") / "trend.json").read_text())
        if "helpdesk" in self.models:
            hd = self.models["helpdesk"]
            self._hd_queries: dict[str, str] = {}
            self._extra["hd_tfidf"] = TfidfScorer(hd.items, hd._item_ids, self._hd_queries)
        self._handlers: dict[str, Callable[[dict], dict]] = {}
        self._specs: list[dict] = []
        self._register()

    # ------------------------------------------------------------------ specs
    @property
    def specs(self) -> list[dict]:
        """Tool definitions for the Messages API (stable order -> cache friendly)."""
        return self._specs

    def _add(self, name: str, description: str, properties: dict, required: list[str], fn) -> None:
        self._specs.append({
            "name": name,
            "description": description,
            "input_schema": {"type": "object", "properties": properties, "required": required,
                             "additionalProperties": False},
        })
        self._handlers[name] = fn

    def _register(self) -> None:
        k_prop = {"type": "integer", "minimum": 1, "maximum": 20, "description": "How many results (default 5)."}
        if "jobs" in self.models:
            self._add(
                "search_jobs",
                "Rank the job board's open postings for a candidate. Call this whenever the user describes "
                "themselves or someone they're helping and wants jobs. Fill the profile fields from what the "
                "user said (the model was trained on profiles with these fields); leave out what you don't know. "
                "Use filter_location only when the user insists on one place ('Remote' counts as a place).",
                {"headline": {"type": "string", "description": "Role title, e.g. 'Site Reliability Engineer'."},
                 "skills": {"type": "array", "items": {"type": "string"}, "description": "Skills as the user wrote them, e.g. ['golang', 'k8s']."},
                 "seniority": {"type": "string", "enum": ["junior", "mid", "senior", "staff"]},
                 "based_in": {"type": "string", "description": "City the candidate lives in, if known."},
                 "open_to_remote": {"type": "boolean"},
                 "summary": {"type": "string", "description": "Anything else they said about experience or wishes."},
                 "filter_location": {"type": "string", "description": "Hard filter: only postings in this location."},
                 "filter_seniority": {"type": "string", "enum": ["junior", "mid", "senior", "staff"]},
                 "k": k_prop},
                ["headline"], self._search_jobs)
            self._add(
                "find_candidates_for_job",
                "Reverse search: the best-matching candidates for one posting. Call this when the user is "
                "hiring, names a job_id from earlier results, or asks who would fit a role.",
                {"job_id": {"type": "string", "description": "A job_id such as 'J0042' from search_jobs."}, "k": k_prop},
                ["job_id"], self._candidates_for_job)
        if "movies" in self.models:
            self._add(
                "recommend_movies",
                "Recommend movies from titles the user loved. Call this when the user names films they "
                "enjoyed (or asks what to watch next). Titles are fuzzy-matched to the catalog; unmatched "
                "titles are reported back so you can ask about them. Results blend taste with what is trending.",
                {"liked_titles": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 30,
                                  "description": "Movie titles the user loved, e.g. ['Inception', 'Arrival']."},
                 "genre": {"type": "string", "description": "Optional genre to keep, e.g. 'Comedy', 'Horror'."},
                 "k": k_prop},
                ["liked_titles"], self._recommend_movies)
        if "books" in self.models:
            self._add(
                "recommend_books",
                "Recommend books from titles the user loved (Goodreads catalog of 10k popular books). Call "
                "this when the user names books they enjoyed or asks what to read next.",
                {"liked_titles": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 30},
                 "k": k_prop},
                ["liked_titles"], self._recommend_books)
        if "helpdesk" in self.models:
            self._add(
                "search_help_center",
                "Find help-center articles for a customer's problem with Ledgerly (invoicing software): "
                "billing, login, invoices, payments, integrations, team, mobile. Call this for any support "
                "question about the product before answering, and base the answer on the returned articles.",
                {"question": {"type": "string", "description": "The customer's problem in their own words."},
                 "k": {"type": "integer", "minimum": 1, "maximum": 5, "description": "How many articles (default 3)."}},
                ["question"], self._search_help)

    # -------------------------------------------------------------- execution
    def run(self, name: str, tool_input: dict) -> dict:
        """Execute a tool. Returns ``{"content": str, "is_error": bool}``."""
        handler = self._handlers.get(name)
        if handler is None:
            return {"content": f"Unknown tool {name!r}.", "is_error": True}
        if not isinstance(tool_input, dict):
            return {"content": "Tool input must be a JSON object.", "is_error": True}
        try:
            return {"content": json.dumps(handler(tool_input), ensure_ascii=False), "is_error": False}
        except ToolError as e:
            return {"content": f"Invalid input: {e}", "is_error": True}

    # ---------------------------------------------------------------- domains
    def _search_jobs(self, a: dict) -> dict:
        profile: dict[str, Any] = {"headline": _str(a.get("headline"), "headline")}
        skills = a.get("skills")
        if skills is not None:
            if not isinstance(skills, list) or not all(isinstance(x, str) for x in skills):
                raise ToolError("skills must be a list of strings")
            profile["skills"] = skills[:20]
        for f in ("seniority", "filter_seniority"):
            if a.get(f) is not None and a[f] not in ("junior", "mid", "senior", "staff"):
                raise ToolError(f"{f} must be one of junior, mid, senior, staff")
        if a.get("seniority"):
            profile["seniority"] = a["seniority"]
        if a.get("based_in"):
            profile["location"] = _str(a["based_in"], "based_in")
        if a.get("open_to_remote") is not None:
            profile["open_to_remote"] = "yes" if a["open_to_remote"] else "no"
        if a.get("summary"):
            profile["summary"] = _str(a["summary"], "summary")
        loc = _str(a.get("filter_location"), "filter_location", required=False)
        sen = a.get("filter_seniority")
        k = _int(a.get("k"), "k", 1, 20, 5)

        def keep(_id, r):
            return (loc is None or str(r.get("location", "")).lower() == loc.lower()) and (sen is None or r.get("seniority") == sen)

        matches = self.models["jobs"].recommend(profile, k=k, filter_fn=keep, explain=True)
        return {"results": [{**_job(m), "matched_on": m.reasons} for m in matches],
                "note": None if matches else "No postings match these filters; try without them."}

    def _candidates_for_job(self, a: dict) -> dict:
        rec = self.models["jobs"]
        job_id = _str(a.get("job_id"), "job_id").upper()
        if job_id not in rec.items:
            raise ToolError(f"unknown job_id {job_id!r}")
        k = _int(a.get("k"), "k", 1, 20, 5)
        out = []
        for m in rec.recommend_queries(job_id, k=k, explain=True):
            r = m.record
            out.append({"candidate_id": m.id, "headline": r.get("headline"), "seniority": r.get("seniority"),
                        "years": r.get("years"), "location": r.get("location"), "skills": r.get("skills"),
                        "score": round(m.score, 3), "matched_on": m.reasons})
        return {"job": {"job_id": job_id, **{k_: rec.items[job_id].get(k_) for k_ in ("title", "company", "location")}},
                "candidates": out}

    def _resolve_titles(self, rec: Recommender, titles: Any) -> tuple[list[str], list[str]]:
        if not isinstance(titles, list) or not titles or not all(isinstance(t, str) for t in titles):
            raise ToolError("liked_titles must be a non-empty list of strings")
        index: dict[str, str] = {}
        for i, r in rec.items.items():
            index.setdefault(str(r.get("title", "")).lower(), i)
        names = list(index)
        found, missing = [], []
        for t in titles[:30]:
            key = t.strip().lower()
            name = key if key in index else next(iter(difflib.get_close_matches(key, names, n=1, cutoff=0.82)), None)
            if name is None:
                missing.append(t)
            else:
                found.append(index[name])
        return list(dict.fromkeys(found)), missing

    def _recommend_movies(self, a: dict) -> dict:
        rec = self.models["movies"]
        found, missing = self._resolve_titles(rec, a.get("liked_titles"))
        k = _int(a.get("k"), "k", 1, 20, 5)
        genre = _str(a.get("genre"), "genre", required=False)
        if not found:
            return {"results": [], "unmatched_titles": missing, "note": "None of these titles are in the catalog."}
        query = history_record(found, rec.items, ["genres", "decade"])
        q = rec.encode_queries([query])[0]
        scores = rec._item_emb.numpy() @ q
        trend = self._extra.get("movie_trend")
        if trend:
            scores = scores + trend["weight"] * np.array([trend["trend"].get(i, 0.0) for i in rec._item_ids])
        out = []
        for n in np.argsort(-scores):
            iid = rec._item_ids[n]
            r = rec.items[iid]
            if iid in found or (genre and genre.lower() not in [g.lower() for g in r.get("genres", [])]):
                continue
            out.append({"movie_id": iid, "title": r["title"], "year": r.get("_year"), "genres": r.get("genres"),
                        "imdb": r.get("_imdb"), "score": round(float(scores[n]), 3)})
            if len(out) >= k:
                break
        return {"based_on": [rec.items[i]["title"] for i in found], "unmatched_titles": missing, "results": out,
                "trend_as_of": trend["as_of"] if trend else None}

    def _recommend_books(self, a: dict) -> dict:
        rec = self.models["books"]
        found, missing = self._resolve_titles(rec, a.get("liked_titles"))
        k = _int(a.get("k"), "k", 1, 20, 5)
        if not found:
            return {"results": [], "unmatched_titles": missing}
        query = history_record(found, rec.items, ["authors", "tags"])
        out = [{"book_id": m.id, "title": m.record["title"], "authors": m.record.get("authors"),
                "tags": m.record.get("tags", [])[:4], "avg_rating": m.record.get("_rating"), "score": round(m.score, 3)}
               for m in rec.recommend(query, k=k)]
        return {"based_on": [rec.items[i]["title"] for i in found], "unmatched_titles": missing, "results": out}

    def _search_help(self, a: dict) -> dict:
        rec = self.models["helpdesk"]
        question = _str(a.get("question"), "question")
        k = _int(a.get("k"), "k", 1, 5, 3)
        # Hybrid of keyword and learned scores: on unseen wordings neither alone is
        # reliable (see examples/helpdesk), the standardised sum is the robust choice.
        self._hd_queries["q"] = question
        tf = self._extra["hd_tfidf"](["q"])[0]
        tt = rec._item_emb.numpy() @ rec.encode_queries([question])[0]
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
        score = z(tf) + z(tt)
        out = []
        for n in np.argsort(-score)[:k]:
            iid = rec._item_ids[n]
            r = rec.items[iid]
            out.append({"article_id": iid, "title": r["title"], "category": r["category"], "body": r["body"],
                        "score": round(float(score[n]), 3)})
        return {"articles": out}
