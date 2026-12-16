"""Score your own system on the benchmark, the way every published number here is scored.

    python -m eval.submit --split reserved_test --predictions my.jsonl
    python -m eval.submit --split dev_eval --predictions my.jsonl --set broad

``my.jsonl``: one JSON object per line with "id" (the passage id in eval/data/inputs-<split>.jsonl.gz)
and "translation". Your system may read anything in inputs-<split>.jsonl.gz and data/, and must not
use the references in eval/data/<split>.jsonl.gz. A passage with no prediction scores as empty.

Prints chrF++ with 95% cluster-bootstrap intervals overall, on the novel stratum and by similarity
band, each with the paired difference to the Akkadian Reader on the same passages.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import checks as C
from . import score as S


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", choices=("dev_eval", "reserved_test"), required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--set", default="primary", choices=("primary", "broad"))
    a = p.parse_args(argv)
    preds = {}
    with open(a.predictions, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                preds[r["id"]] = r.get("translation") or ""
    rows = C.load(a.split)
    for r in rows:
        r["submitted"] = preds.get(r["id"], "")
    scored = [r for r in rows if a.set in r["sets"]]
    missing = sum(1 for r in scored if r["id"] not in preds)
    print(f"{a.split}, {a.set} set: {len(scored):,} passages, {missing:,} without a prediction (scored as empty)")
    print(f"chrF++ signature: {S.signature()}\n")
    for sub in ["overall", "novel"] + [f"similarity:{b}" for b in C.BINS]:
        check = {"split": a.split, "set": a.set, "subset": sub, "system": "submitted", "against": "reader"}
        if not C.select(rows, check):
            continue
        got = C.compute(rows, check)
        d = got["diff"]
        print(f"{sub:<24s} n={got['items']:<6d} yours {S.fmt(got['chrf'])}   reader {got['against_point']:.2f}   "
              f"yours minus reader {-d['point']:+.2f} [{-d['upper']:.2f}, {-d['lower']:.2f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
