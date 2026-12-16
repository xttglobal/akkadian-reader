"""How much a random split inflates a score: the translation memory under the frozen split and random splits.

    python paper/experiments/split_tm.py OUT_DIR [--seeds 1 2 3]

One pool: the training passages (data/pool.jsonl.gz) plus the primary development passages
(eval/data/dev_eval.jsonl.gz with their sources from inputs-dev_eval.jsonl.gz). Every split has a test
set of the same size as the primary development set and trains on the rest:

* frozen: the benchmark's own cluster-disjoint split;
* units: test passages drawn uniformly (numpy default_rng(seed).permutation);
* documents / clusters: whole documents / whole evidence clusters, in a seeded random order, until the
  test set reaches the size (the last group may overshoot it).

The translation memory is the release's: the translation of the top-1 passage of a character 3- to
5-gram TF-IDF index fitted on that split's training passages (akkadian_reader.retrieval, the reader's
own search). Scores are corpus chrF++ with 95% intervals over the frozen evidence clusters
(eval.score). Duplicate shares: "exact" = the test passage's normalised source equals a training
passage's; "near" = not exact and top-1 similarity >= 0.8.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from akkadian_reader import normalise as nz  # noqa: E402
from akkadian_reader import prompt as P  # noqa: E402
from akkadian_reader.retrieval import Index  # noqa: E402
from eval import score as S  # noqa: E402

EDGES = (0.378, 0.744)


def read(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def units() -> list[dict]:
    """Every passage of the experiment pool: id, document, cluster, source text, reference, frozen side."""
    out = [{"id": r["id"], "document": r["document"], "cluster": r["cluster"], "text": " ".join(r["lines"]),
            "ref": r["translation"], "frozen_test": False} for r in read(ROOT / "data/pool.jsonl.gz")]
    src = {r["id"]: " ".join(x["text"] for x in r["source_lines"])
           for r in read(ROOT / "eval/data/inputs-dev_eval.jsonl.gz")}
    out += [{"id": r["id"], "document": r["document"], "cluster": r["cluster"], "text": src[r["id"]],
             "ref": r["ref"], "frozen_test": True}
            for r in read(ROOT / "eval/data/dev_eval.jsonl.gz") if "primary" in r["sets"]]
    return out


def by_groups(us: list[dict], key: str, size: int, seed: int) -> np.ndarray:
    groups: dict[str, list[int]] = {}
    for i, u in enumerate(us):
        groups.setdefault(u[key], []).append(i)
    names = sorted(groups)
    test: list[int] = []
    for g in np.random.default_rng(seed).permutation(len(names)):
        if len(test) >= size:
            break
        test += groups[names[g]]
    mask = np.zeros(len(us), dtype=bool)
    mask[test] = True
    return mask


def run(us: list[dict], test_mask: np.ndarray, name: str) -> dict:
    t0 = time.time()
    train = [u for u, t in zip(us, test_mask) if not t]
    test = [u for u, t in zip(us, test_mask) if t]
    index = Index([nz.normalise(u["text"]) for u in train])
    hits = []
    for s in range(0, len(test), 1024):
        hits += index.search([u["text"] for u in test[s:s + 1024]], P.DEPTH)
    keys = {nz.normalise(u["text"]) for u in train}
    tm, sim, exact, near, same_doc, same_cluster = [], [], [], [], [], []
    for u, h in zip(test, hits):
        if h:
            j, s = h[0]
            tm.append(train[j]["ref"])
            sim.append(s)
            same_doc.append(train[j]["document"] == u["document"])
            same_cluster.append(train[j]["cluster"] == u["cluster"])
        else:
            tm.append("")
            sim.append(0.0)
            same_doc.append(False)
            same_cluster.append(False)
        ex = nz.normalise(u["text"]) in keys
        exact.append(ex)
        near.append((not ex) and sim[-1] >= 0.8)
    refs = [u["ref"] for u in test]
    clusters = [u["cluster"] for u in test]
    sim_a = np.array(sim)

    def part(mask) -> dict:
        idx = [i for i, m in enumerate(mask) if m]
        return S.score([tm[i] for i in idx], [refs[i] for i in idx], [clusters[i] for i in idx])["chrf"]

    clean = [not (e or n) for e, n in zip(exact, near)]
    out = {"split": name, "test": len(test), "train": len(train),
           "chrf": S.score(tm, refs, clusters)["chrf"],
           "exact": float(np.mean(exact)), "near": float(np.mean(near)),
           "top1_same_document": float(np.mean(same_doc)), "top1_same_cluster": float(np.mean(same_cluster)),
           "share_high": float(np.mean(sim_a >= EDGES[1])),
           "chrf_low": part(sim_a < EDGES[0])["point"], "chrf_high": part(sim_a >= EDGES[1])["point"],
           "chrf_without_duplicates": part(clean)}
    print(f"{name:<14s} test {len(test):,}  chrF++ {S.fmt(out['chrf'])}  {time.time() - t0:.0f} s", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    us = units()
    frozen = np.array([u["frozen_test"] for u in us])
    size = int(frozen.sum())
    print(f"pool {len(us):,} passages, test size {size:,}", flush=True)
    results = [run(us, frozen, "frozen")]
    for seed in a.seeds:
        perm = np.random.default_rng(seed).permutation(len(us))
        mask = np.zeros(len(us), dtype=bool)
        mask[perm[:size]] = True
        results.append(run(us, mask, f"units-{seed}"))
        results.append(run(us, by_groups(us, "document", size, seed), f"documents-{seed}"))
        results.append(run(us, by_groups(us, "cluster", size, seed), f"clusters-{seed}"))
    (a.out / "splits.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
