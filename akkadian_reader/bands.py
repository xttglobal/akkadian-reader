"""How far to trust an output: the band of its nearest training passage, with that band's measured score.

The reader is best where its training data holds similar text. ``nearest`` is the retrieval score
(character n-gram TF-IDF cosine) of the most similar passage in the pool. Its band, cut at the
quartiles of that score over the training passages, comes with the chrF++ this model scored against
the edition on held-out test passages of the same band (``bands.json``, written by
``python -m eval.report``).

Band 0 means no pool passage shares a character n-gram with the input. On the test set these are
mostly very short or broken lines ("[...]"), which is why that band scores high; a long input with
no neighbour is unusual and deserves care.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parent / "bands.json"


@lru_cache(maxsize=1)
def table() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


def band(nearest: float | None) -> int:
    if nearest is None:
        return 0
    lo, mid, hi = table()["edges"]
    return 1 if nearest < lo else 2 if nearest < mid else 3 if nearest < hi else 4


def describe(nearest: float | None) -> dict:
    """{"nearest", "band", "band_chrf"}: the band and the test chrF++ of passages in it."""
    b = band(nearest)
    row = next(r for r in table()["bands"] if r["band"] == b)
    return {"nearest": nearest, "band": b, "band_chrf": row["chrf"]}
