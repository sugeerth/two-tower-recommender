"""Turn arbitrary records (plain text or dicts of fields) into token lists.

The featurizer is deliberately simple and dependency-free so that the exact
same logic can be mirrored in other runtimes (see ``web/`` for the JavaScript
port used by the browser demo). Keep the two in sync if you change it.

Tokens produced for a record:

* ``word`` for every lowercase alphanumeric word in every text value;
* ``field=value`` for short categorical values (e.g. ``seniority=senior``),
  so the model can tell "python in the title" from "python in the skills";
* optionally ``word_a_word_b`` bigrams for a little phrase awareness;
* for **ID fields** (names ending in ``_id`` / ``_ids``) *only* ``field=value``
  tokens, e.g. ``liked_ids=b42``. These give every item (or every item in a
  user's history) its own learned embedding: collaborative filtering inside
  the two-tower model.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Union

Record = Union[str, Mapping[str, Any]]

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")

__all__ = ["Record", "tokenize_text", "featurize", "record_to_text"]


def tokenize_text(text: str) -> list[str]:
    """Lowercase and split into word tokens (keeps ``c++``, ``c#``, ``node.js``)."""
    words = _WORD_RE.findall(str(text).lower())
    # Strip trailing punctuation like "python." or "sql-" left by the regex.
    return [w.rstrip(".-") for w in words if w.rstrip(".-")]


def _values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, frozenset)):
        return [str(v) for v in value if v is not None and str(v).strip()]
    s = str(value).strip()
    return [s] if s else []


def featurize(record: Record, bigrams: bool = True, max_categorical_words: int = 3) -> list[str]:
    """Convert a record into a list of tokens.

    Args:
        record: Either free text, or a mapping of field name -> value. Values
            may be strings, numbers or lists (e.g. ``{"skills": ["go", "sql"]}``).
            Fields named ``id`` and fields starting with ``_`` (display-only
            metadata such as ``_rating``) are ignored.
        bigrams: Also emit adjacent-word bigrams for free-text values.
        max_categorical_words: Values with at most this many words also emit a
            ``field=value`` token.
    """
    if isinstance(record, str):
        fields: list[tuple[str | None, list[str]]] = [(None, [record])]
    else:
        fields = [
            (str(k).lower(), _values(v))
            for k, v in record.items()
            if str(k).lower() != "id" and not str(k).startswith("_")
        ]

    tokens: list[str] = []
    for name, values in fields:
        if name is not None and (name.endswith("_id") or name.endswith("_ids")):
            tokens.extend(f"{name}={str(v).strip().lower()}" for v in values)
            continue
        for value in values:
            words = tokenize_text(value)
            if not words:
                continue
            tokens.extend(words)
            if bigrams and len(words) > 1:
                tokens.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
            if name is not None and len(words) <= max_categorical_words:
                tokens.append(f"{name}={'_'.join(words)}")
    return tokens


def record_to_text(record: Record) -> str:
    """Human-readable one-line rendering of a record (for display / logs)."""
    if isinstance(record, str):
        return record
    parts = []
    for k, v in record.items():
        if str(k).lower() == "id" or str(k).startswith("_") or v is None:
            continue
        if isinstance(v, (list, tuple, set)):
            v = ", ".join(str(x) for x in v)
        parts.append(f"{k}: {v}")
    return " | ".join(parts)
