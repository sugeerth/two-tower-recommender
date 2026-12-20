"""Load queries / items / interactions from CSV, JSON or JSONL files.

File conventions (column names are configurable everywhere):

* **records** (queries or items): one row/object per record with an ``id``
  column; every other column is a feature. In CSV, a tag-like cell (``;``
  separated, no spaces in the parts) becomes a list:
  ``"python;sql;docker"`` -> ``["python", "sql", "docker"]``. Prose such as
  ``"fast; reliable services"`` stays a string.
* **interactions**: rows with ``query_id`` and ``item_id`` columns.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

__all__ = ["load_records", "load_interactions"]


def _maybe_list(value: Any) -> Any:
    if not isinstance(value, str) or ";" not in value:
        return value
    parts = [p.strip() for p in value.split(";") if p.strip()]
    return parts if all(" " not in p for p in parts) else value


def _rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            return [
                {k: _maybe_list(v) for k, v in row.items()}
                for row in csv.DictReader(f)
            ]
    if suffix in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):  # {id: record}
            return [{"id": k, **(v if isinstance(v, dict) else {"text": v})} for k, v in data.items()]
        return list(data)
    raise ValueError(f"unsupported file type {suffix!r} (use .csv, .json or .jsonl)")


def load_records(path: str | Path, id_col: str = "id", fields: list[str] | None = None) -> dict[str, Any]:
    """Load ``{id: record}`` from a file, optionally keeping only ``fields``."""
    out: dict[str, Any] = {}
    for n, row in enumerate(_rows(path)):
        rid = str(row.get(id_col, n))
        rec = {k: v for k, v in row.items() if k != id_col and (fields is None or k in fields)}
        out[rid] = rec
    return out


def load_interactions(
    path: str | Path, query_col: str = "query_id", item_col: str = "item_id"
) -> list[tuple[str, str]]:
    """Load positive ``(query_id, item_id)`` pairs from a file."""
    rows = _rows(path)
    if rows and (query_col not in rows[0] or item_col not in rows[0]):
        raise KeyError(f"{path}: expected columns {query_col!r} and {item_col!r}, found {sorted(rows[0])}")
    return [(str(r[query_col]), str(r[item_col])) for r in rows]
