"""The paper's example passages, drawn at random by a rule fixed before looking at any output.

    python paper/experiments/examples.py > paper/experiments/out/examples.json

Candidates: primary development passages in the Claude sample whose edition translation has 8 to 30
words. Draw (numpy default_rng(0), in id order): one passage from each similarity band 1 to 4, then two
more from band 1, the band with no close parallel in training. Written as JSON: for each, the text, its
period and genre, its band and novelty, its transliteration lines, the edition's translation and the
reader's.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BANDS = {1: "<0.378", 2: "0.378-0.540", 3: "0.540-0.744", 4: ">=0.744"}
DRAW = (1, 2, 3, 4, 1, 1)


def read(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main() -> int:
    inputs = {r["id"]: r for r in read(ROOT / "eval/data/inputs-dev_eval.jsonl.gz")}
    rows = sorted((r for r in read(ROOT / "eval/data/dev_eval.jsonl.gz")
                   if "primary" in r["sets"] and "claude" in r.get("samples", [])
                   and 8 <= len(r["ref"].split()) <= 30), key=lambda r: r["id"])
    rng = np.random.default_rng(0)
    taken: set[str] = set()
    out = []
    for band in DRAW:
        pool = [r for r in rows if r["similarity"] == BANDS[band] and r["id"] not in taken]
        r = pool[int(rng.integers(len(pool)))]
        taken.add(r["id"])
        src = inputs[r["id"]]
        out.append({"id": r["id"], "text": r["document"].split(":", 1)[1], "period": src.get("period"),
                    "genre": src.get("genre"), "band": band, "novel": bool(r["novel"]),
                    "lines": [f"{x.get('label') or ''} {x['text']}".strip() for x in src["source_lines"]],
                    "edition": " ".join(r["ref"].split()), "reader": " ".join((r["reader"] or "").split())})
    sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
