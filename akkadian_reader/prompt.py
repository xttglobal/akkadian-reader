"""The model's input: a plain-text prompt with metadata, parallel passages, dictionary and source.

Layout (the model was trained and evaluated on exactly this text)::

    # Transliteration to English
    Project: …; language: …; genre: …; period: …; provenience: …
    ## Parallels
    (1) <parallel source line 1>
        <parallel source line 2>
    = <its translation>
    ## Dictionary
    <form>: <cf>[<gw>]<POS>, <cf>[<gw>]<POS>
    ## Source
    <label> <source line>
    ## Translation

Every line ends with a newline; the model continues after ``## Translation`` and stops at its end
of text token.

Parallels fill the prompt up to ``PROMPT_BUDGET`` tokens: retrieved pool passages are taken in
retrieval order, whole, skipping passages whose translation is empty or broken, each if it still
fits the tokens the rest of the prompt leaves. If the rendered prompt is still over budget, it is
trimmed in a fixed order (weakest parallels down to two, then extra dictionary candidates, then the
remaining parallels, then dictionary forms) and the parallel block is selected again within a
smaller allowance, up to four times. The source is never trimmed.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADER = "# Transliteration to English"
SEC_PARALLELS = "## Parallels"
SEC_DICTIONARY = "## Dictionary"
SEC_SOURCE = "## Source"
SEC_TRANSLATION = "## Translation"
PROMPT_BUDGET = 6000
DEPTH = 256            # retrieved passages considered for the parallel block
RETRIES = 4
DICT_CANDIDATES = 3
_WS = re.compile(r"\s+")
_SECTION_LINE = re.compile(r"(^|\n)##? ")
DEFAULT_POOL = Path(__file__).resolve().parents[1] / "data" / "pool.jsonl.gz"

# Trimming steps, in order: (item, floor). One step removes one item.
TRIM_ORDER = (("parallels", 2), ("candidates", 1), ("parallels", 1), ("parallels", 0), ("forms", 0))


def one_line(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _label_text(label, text) -> str:
    return f"{label} {text}".strip() if label else str(text).strip()


def meta_line(project: str | None = None, languages: list[str] | None = None, genre: str | None = None,
              period: str | None = None, provenience: str | None = None) -> str:
    items = [("Project", project), ("language", ", ".join(languages or []) or None), ("genre", genre),
             ("period", period), ("provenience", provenience)]
    return "; ".join(f"{k}: {one_line(str(v))}" for k, v in items if v)


@dataclass
class Passage:
    """One passage to translate. ``source_lines``: [{"label": str, "text": str, "language": str}]."""
    source_lines: list[dict]
    project: str | None = None
    languages: list[str] = field(default_factory=list)
    genre: str | None = None
    period: str | None = None
    provenience: str | None = None

    def meta(self) -> str:
        return meta_line(self.project, self.languages, self.genre, self.period, self.provenience)

    def source(self) -> list[str]:
        return [_label_text(x.get("label"), x["text"]) for x in self.source_lines]

    def search_text(self) -> str:
        return " ".join(x["text"] for x in self.source_lines)


class _Parts:
    def __init__(self, meta: str, parallels: list, forms: list, source: list[str]):
        self.meta, self.parallels, self.forms, self.source = meta, parallels, forms, source

    def text(self) -> str:
        out = [HEADER]
        if self.meta:
            out.append(self.meta)
        if self.parallels:
            out.append(SEC_PARALLELS)
            for i, (src, tr) in enumerate(self.parallels, 1):
                out.append(f"({i}) {src[0]}")
                out += [f"    {s}" for s in src[1:]]
                out.append(f"= {tr}")
        forms = [(f, c) for f, c in self.forms if c]
        if forms:
            out.append(SEC_DICTIONARY)
            out += [f"{f}: {', '.join(c)}" for f, c in forms]
        out.append(SEC_SOURCE)
        out += self.source
        out.append(SEC_TRANSLATION)
        return "\n".join(out) + "\n"

    def drop(self, what: str, floor: int) -> bool:
        if what == "parallels" and len(self.parallels) > floor:
            self.parallels.pop()
        elif what == "candidates":
            sizes = [len(c) for _, c in self.forms]
            if not sizes or max(sizes) <= max(floor, 1):
                return False
            top = max(sizes)
            i = max(j for j, s in enumerate(sizes) if s == top)
            self.forms[i][1].pop()
        elif what == "forms" and len([f for f in self.forms if f[1]]) > floor:
            self.forms.pop()
        else:
            return False
        return True

    def counts(self) -> dict:
        return {"parallels": len(self.parallels), "forms": len([f for f in self.forms if f[1]]),
                "candidates": sum(len(c) for _, c in self.forms)}


@dataclass
class Rendered:
    prompt: str
    tokens: int
    kept: dict
    dropped: dict
    over_budget: bool


def render(passage: Passage, parallels: list[tuple[list[str], str]], dictionary: list[dict], count,
           budget: int = PROMPT_BUDGET) -> Rendered:
    """Render with the given parallels (source lines, translation) and dictionary items, trimmed to
    ``budget`` tokens. ``count`` maps text to its token count (no special tokens)."""
    pars = [([one_line(s) for s in src] or [""], one_line(tr)) for src, tr in parallels]
    forms = []
    for item in dictionary:
        cands = [f"{c['cf']}[{c.get('gw') or ''}]{c.get('pos') or ''}"
                 for c in (item.get("candidates") or [])[:DICT_CANDIDATES] if c.get("cf")]
        if cands:
            forms.append((item["form"], cands))
    source = passage.source()
    if not source or not any(s.strip() for s in source):
        raise ValueError("empty source")
    parts = _Parts(passage.meta(), pars, forms, source)
    full = parts.counts()
    n = count(parts.text())
    for what, floor in TRIM_ORDER:
        while n > budget and parts.drop(what, floor):
            n = count(parts.text())
        if n <= budget:
            break
    kept = parts.counts()
    return Rendered(parts.text(), n, kept, {k: full[k] - kept[k] for k in full if full[k] != kept[k]}, n > budget)


# ---------------------------------------------------------------- the pool of parallel passages

class Pool:
    """Translated training passages that may be shown as parallels, in index order."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.by_id = {r["id"]: i for i, r in enumerate(rows)}
        self._costs: list[int] | None = None

    @classmethod
    def load(cls, path: Path | str = DEFAULT_POOL) -> "Pool":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return cls([json.loads(x) for x in f if x.strip()])

    def __len__(self) -> int:
        return len(self.rows)

    def index_texts(self) -> list[str]:
        """Raw texts the retrieval index is built from (normalised by the index)."""
        return [" ".join(r["lines"]) for r in self.rows]

    def costs(self, count_many) -> list[int]:
        """Tokens one passage adds to the parallel block (its lines and translation, plus markers)."""
        if self._costs is None:
            lines = [[one_line(s) for s in r["lines"]] or [""] for r in self.rows]
            counts = count_many([s for ls in lines for s in ls])
            tr = count_many([one_line(r["translation"]) for r in self.rows])
            out, k = [], 0
            for i, ls in enumerate(lines):
                c = counts[k:k + len(ls)]
                k += len(ls)
                out.append(sum(c) + 3 * len(c) + tr[i] + 3)
            self._costs = out
        return self._costs

    def parallel(self, i: int) -> tuple[list[str], str]:
        r = self.rows[i]
        return r["lines"], r["translation"]


def _fill(hits, pool: Pool, costs: list[int], allowance: int) -> list[int]:
    out, used = [], 0
    for i, _ in hits:
        if not pool.rows[i]["showable"]:
            continue
        if used + costs[i] <= allowance:
            out.append(i)
            used += costs[i]
    return out


def select_parallels(passage: Passage, hits: list[tuple[int, float]], dictionary: list[dict], pool: Pool,
                     count, count_many, budget: int = PROMPT_BUDGET) -> tuple[list[int], Rendered]:
    """Pool rows shown as parallels (in retrieval order) and the rendered prompt."""
    costs = pool.costs(count_many)
    rest = render(passage, [], dictionary, count, budget=10**9).tokens
    allowance = budget - rest - 4
    for attempt in range(RETRIES + 1):
        chosen = set(_fill(hits, pool, costs, max(allowance, 0)))
        sel = [i for i, _ in hits if i in chosen]
        rd = render(passage, [pool.parallel(i) for i in sel], dictionary, count, budget)
        if not rd.dropped or attempt == RETRIES:
            break
        allowance -= max(16, rd.tokens - budget + 16)
    kept = sel[:rd.kept["parallels"]]
    final = render(passage, [pool.parallel(i) for i in kept], dictionary, count, budget)
    return kept, final


def parse_output(text: str) -> tuple[str | None, str]:
    """Strict parse of generated text cut at the end marker: (translation, status)."""
    translation = text.strip()
    if not translation:
        return None, "empty"
    if _SECTION_LINE.search(translation):
        return None, "section_marker_in_translation"
    return translation, "ok"
