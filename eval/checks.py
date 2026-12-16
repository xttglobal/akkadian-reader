"""What a reported number is: a split, a set, a subset, a system and (optionally) the system it is paired with.

A check selects rows of one evaluation file and scores one column against the reference with
``eval.score``. Rows carry everything a check needs: set membership, the frozen similarity bin and
novelty flag, period and genre, and every system's output.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from . import score as S

DATA = Path(__file__).resolve().parent / "data"
FILES = {"reserved_test": "reserved", "dev_eval": "dev_eval", "bar": "bar", "older_expert": "older-expert"}

# Systems scored on a sample of the development set only.
SAMPLED = {"claude_bare": "claude", "claude_context": "claude", "claude_wide": "claude"}

# Frozen bins of the top-1 similarity to training (train-quartile edges).
BINS = ("<0.378", "0.378-0.540", "0.540-0.744", ">=0.744", "no_neighbour")

PERIODS = (
    ("Old Babylonian and Old Assyrian", {"Old Babylonian", "Old Assyrian"}),
    ("Middle Babylonian", {"Middle Babylonian"}),
    ("Middle Assyrian", {"Middle Assyrian"}),
    ("Neo-Assyrian", {"Neo-Assyrian"}),
    ("Neo-Babylonian and Achaemenid", {"Neo-Babylonian", "Achaemenid"}),
    ("Hellenistic and Parthian", {"Hellenistic", "Seleucid", "Parthian"}),
)
OTHER_PERIOD = "Other or undated"

# Coarse genre classes: the first class with a keyword in the case-folded catalogue genre.
GENRES = (
    ("letter", ("letter",)),
    ("administrative", ("administrative", "legal", "list", "receipt", "account", "loan", "contract", "decree",
                        "grant", "note", "docket", "inventory", "memorandum", "label", "sale", "lawsuit")),
    ("royal", ("royal",)),
    ("scholarly", ("omen", "astrolog", "astronom", "diary", "goal-year", "planetary", "lunar", "lexical",
                   "medical", "extispicy", "commentary", "mathemat", "query", "report")),
    ("literary_religious", ("literary", "incantation", "prayer", "ritual", "hymn", "lament", "myth", "epic",
                            "proverb", "treaty", "oath")),
)


def period_group(period: str | None) -> str:
    for name, members in PERIODS:
        if period in members:
            return name
    return OTHER_PERIOD


def genre_class(genre: str | None) -> str:
    g = (genre or "").strip().lower()
    if not g:
        return "unknown"
    for name, needles in GENRES:
        if any(n in g for n in needles):
            return name
    return "other"


def load(split: str) -> list[dict]:
    with gzip.open(DATA / f"{FILES[split]}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def select(rows: list[dict], check: dict) -> list[dict]:
    out = [r for r in rows if check["set"] in r["sets"]]
    sub = check["subset"]
    kind, _, value = sub.partition(":")
    if sub == "novel":
        out = [r for r in out if r["novel"]]
    elif sub == "cnn_clean":
        out = [r for r in out if r.get("cnn_clean")]
    elif kind == "similarity":
        out = [r for r in out if r["similarity"] == value]
    elif kind == "period":
        out = [r for r in out if period_group(r.get("period")) == value]
    elif kind == "genre":
        out = [r for r in out if genre_class(r.get("genre")) == value]
    elif sub != "overall":
        raise ValueError(f"unknown subset {sub!r}")
    sample = SAMPLED.get(check["system"])
    if sample:
        out = [r for r in out if sample in r.get("samples", [])]
    return out


def compute(rows: list[dict], check: dict) -> dict:
    """Score ``check``. With "against", the result's "diff" is the against-system minus this system."""
    items = select(rows, check)
    clusters = [r["cluster"] for r in items]
    if check["system"] == "stats":
        # The older-expert letters ship as chrF++ sufficient statistics only (no text).
        return S.score_stats([r["stats"] for r in items], clusters)
    refs = [r["ref"] for r in items]
    system = [r.get(check["system"]) or "" for r in items]
    if not check.get("against"):
        return S.score(system, refs, clusters)
    other = [r.get(check["against"]) or "" for r in items]
    res = S.score(other, refs, clusters, baseline=system)
    return {"items": res["items"], "clusters": res["clusters"], "chrf": res["baseline"], "diff": res["diff"],
            "against_point": res["chrf"]["point"]}


def key(check: dict) -> tuple:
    return (check["split"], check["set"], check["subset"], check["system"], check.get("against"))
