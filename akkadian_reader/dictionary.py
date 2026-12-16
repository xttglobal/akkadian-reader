"""Dictionary candidates per word form, from the lemmatisation of the training texts.

The table (``data/dictionary.json.gz``) holds, for every normalised word form seen in a lemmatised
training text, its three most frequent analyses (citation form, guide word, part of speech, count),
ordered by descending count and then lexicographically. It is keyed by the language group of the
line (``akk-x-neoass`` -> ``akk``) and the normalised form; when that key is missing, the form alone
(pooled over language groups) is tried.

``unit_items`` gives one item per distinct normalised form of a passage, in first-occurrence order,
with an empty candidate list for unknown forms (the prompt shows only forms with candidates).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from . import normalise as nz

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "dictionary.json.gz"


class Dictionary:
    def __init__(self, keyed: dict[tuple[str, str], list[dict]], form: dict[str, list[dict]]):
        self._keyed = keyed
        self._form = form

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH) -> "Dictionary":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            raw = json.load(f)

        def cands(rows):
            return [{"cf": cf, "gw": gw, "pos": pos, "n": n} for cf, gw, pos, n in rows]

        keyed = {(g, f): cands(c) for g, f, c in raw["keyed"]}
        form = {f: cands(c) for f, c in raw["form"]}
        return cls(keyed, form)

    def lookup(self, language: str | None, form: str) -> list[dict]:
        hit = self._keyed.get((nz.language_group(language), form))
        if hit:
            return [dict(c) for c in hit]
        hit = self._form.get(form)
        return [dict(c) for c in hit] if hit else []

    def unit_items(self, source_lines: list[dict]) -> list[dict]:
        """``source_lines``: [{"text", "language"?}]; a line without a language uses the pooled table."""
        seen: dict[str, dict] = {}
        for line in source_lines:
            for f in nz.words(line.get("text")):
                if f not in seen:
                    seen[f] = {"form": f, "candidates": self.lookup(line.get("language"), f)}
        return list(seen.values())
