"""From a passage of transliteration to the model's input: prompt text, token ids and output bound."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import normalise as nz
from . import prompt as P
from .dictionary import Dictionary
from .retrieval import Index

BASE_MODEL = "Qwen/Qwen3-4B-Base"
BASE_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
MAX_NEW_TOKENS = 448
# Output bound by source length in tokens: the first edge >= the source's token count gives the bound.
BOUND_EDGES = (8, 11, 13, 15, 17, 19, 21, 24, 26, 29, 32, 36, 41, 47, 56, 68, 87, 118, 182, 1091)
BOUNDS = (80, 80, 88, 88, 88, 88, 96, 96, 120, 120, 120, 120, 120, 136, 136, 144, 176, 224, 264, 448)


BACKGROUND = Path(__file__).resolve().parents[1] / "data" / "withdrawn-ngrams.json.gz"


def load_background(path: Path = BACKGROUND) -> dict | None:
    """N-gram document frequencies of the pool passages this release does not redistribute (see Index)."""
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


class SpecialTokenInText(ValueError):
    pass


class Tokens:
    """The base model's tokenizer, used without special tokens; text containing one is refused."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.eos_id = tokenizer.eos_token_id
        if self.eos_id is None:
            raise ValueError("tokenizer has no EOS token")
        self.special = frozenset(getattr(tokenizer, "all_special_ids", []) or []) | {self.eos_id}

    @classmethod
    def load(cls, name_or_path: str = BASE_MODEL, revision: str | None = BASE_REVISION) -> "Tokens":
        from transformers import AutoTokenizer
        kw = {"revision": revision} if revision and not Path(name_or_path).exists() else {}
        return cls(AutoTokenizer.from_pretrained(name_or_path, **kw))

    def ids(self, text: str) -> list[int]:
        out = list(self.tok(text, add_special_tokens=False)["input_ids"])
        if self.special.intersection(out):
            raise SpecialTokenInText(f"special token inside text {text[:80]!r}")
        return out

    def count(self, text: str) -> int:
        return len(self.ids(text))

    def count_many(self, texts: list[str], batch: int = 4096) -> list[int]:
        out: list[int] = []
        for i in range(0, len(texts), batch):
            out += [len(x) for x in self.tok(texts[i:i + batch], add_special_tokens=False)["input_ids"]]
        return out

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)


def row_bound(source_tokens: int) -> int:
    for edge, b in zip(BOUND_EDGES, BOUNDS):
        if source_tokens <= edge:
            return min(MAX_NEW_TOKENS, b)
    return MAX_NEW_TOKENS


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


@dataclass
class Prepared:
    passage: P.Passage
    prompt: str
    ids: list[int]
    bound: int
    parallels: list[str]          # pool ids shown as parallels, in prompt order
    rendered: P.Rendered
    nearest: float | None = None  # similarity of the most similar pool passage (None: no shared n-gram)


class Reader:
    """Pool + retrieval index + dictionary + tokenizer. Building the index takes about 15 s."""

    def __init__(self, tokens: Tokens, pool: P.Pool | None = None, dictionary: Dictionary | None = None,
                 background: dict | None = None):
        self.tokens = tokens
        self.pool = pool or P.Pool.load()
        self.dictionary = dictionary or Dictionary.load()
        if background is None and pool is None:
            background = load_background()
        self.index = Index([nz.normalise(t) for t in self.pool.index_texts()], background)
        self.pool.costs(tokens.count_many)

    def prepare(self, passage: P.Passage) -> Prepared:
        hits = self.index.search([passage.search_text()], P.DEPTH)[0]
        items = self.dictionary.unit_items(passage.source_lines)
        kept, rd = P.select_parallels(passage, hits, items, self.pool, self.tokens.count, self.tokens.count_many)
        ids = self.tokens.ids(rd.prompt)
        src = self.tokens.count("\n".join(x["text"] for x in passage.source_lines))
        return Prepared(passage, rd.prompt, ids, row_bound(src), [self.pool.rows[i]["id"] for i in kept], rd,
                        hits[0][1] if hits else None)


def passage_from_row(row: dict) -> P.Passage:
    """A passage from a JSON row: {"source_lines": [{"label", "text", "language"?}], "project"?,
    "languages"?, "genre"?, "period"?, "provenience"?}. A plain {"text": "...", "language"?: "akk-x-neoass"}
    row is one unlabelled line per input line, each with that language.

    A line's language (an ORACC language code) selects the dictionary entries of its language group; a
    line without one is looked up in the table pooled over all languages, as unlemmatised lines were in
    the evaluation."""
    lines = row.get("source_lines")
    if lines is None:
        lines = [{"label": None, "text": t, "language": row.get("language")}
                 for t in str(row.get("text", "")).splitlines() if t.strip()]
    return P.Passage(lines, row.get("project"), list(row.get("languages") or []), row.get("genre"),
                     row.get("period"), row.get("provenience"))
