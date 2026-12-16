"""chrF++ with cluster-resampled bootstrap intervals.

This is the metric behind every number in the model card, reduced to what those numbers need:

* chrF++ is sacrebleu's corpus-level ``CHRF(word_order=2)`` (character 6-grams, word 2-grams, beta 2,
  case-sensitive, whitespace ignored), with one reference per item. Its sacrebleu signature is
  printed by ``python -m eval.verify``.
* Each item's sufficient statistics are computed once. The corpus score is the score of their sum.
* Intervals are 95% percentile intervals from a bootstrap over evidence clusters: items are grouped
  by ``cluster``, cluster statistics are summed, and 1,000 resamples are drawn as multinomial
  cluster multiplicities from ``numpy.random.default_rng(0)``. Clusters are indexed in sorted order
  of their ids, so the draws do not depend on item order.
* A paired difference uses the same draws for both systems.

The item statistics use two private sacrebleu helpers (``_extract_corpus_statistics`` and
``_compute_score_from_stats``); sacrebleu and numpy are pinned to the versions the results were
produced with (see pyproject.toml).
"""

from __future__ import annotations

import numpy as np
from sacrebleu.metrics import CHRF

RESAMPLES = 1000
SEED = 0
LEVEL = 0.95

_CHRF_PP = CHRF(word_order=2)


def signature() -> str:
    _CHRF_PP.corpus_score(["a"], [["a"]])  # fixes the reference count (one) in the signature
    return _CHRF_PP.get_signature().format()


def item_stats(hyps: list[str], refs: list[str]) -> np.ndarray:
    """Per-item chrF++ sufficient statistics, one row per (hypothesis, reference) pair."""
    if len(hyps) != len(refs):
        raise ValueError("one hypothesis per reference")
    return np.asarray(_CHRF_PP._extract_corpus_statistics(list(hyps), [list(refs)]), dtype=float)


def chrf_of(stats_sum) -> float:
    return float(_CHRF_PP._compute_score_from_stats([int(round(x)) for x in stats_sum]).score)


def resample_weights(n_clusters: int, resamples: int = RESAMPLES, seed: int = SEED) -> np.ndarray:
    """Cluster multiplicities of each bootstrap draw (resamples x n_clusters)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=resamples)


def _interval(draws: np.ndarray) -> tuple[float, float]:
    tail = (1.0 - LEVEL) / 2
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))


def score(hyps: list[str], refs: list[str], clusters: list[str], baseline: list[str] | None = None,
          resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """chrF++ of ``hyps`` with its interval; with ``baseline``, also ``hyps`` minus ``baseline``.

    Returns {"items", "clusters", "chrf": {point, lower, upper}} and, with a baseline,
    "baseline": {point, lower, upper} and "diff": {point, lower, upper}.
    """
    n = len(hyps)
    if not (len(refs) == len(clusters) == n):
        raise ValueError("hypotheses, references and clusters must align")
    if n == 0:
        return {"items": 0, "clusters": 0}
    if baseline is not None and len(baseline) != n:
        raise ValueError("one baseline hypothesis per item")
    return score_stats(item_stats(hyps, refs), clusters,
                       None if baseline is None else item_stats(baseline, refs), resamples, seed)


def score_stats(a: np.ndarray, clusters: list[str], b: np.ndarray | None = None,
                resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """``score`` from per-item sufficient statistics (``item_stats`` rows) instead of text."""
    n = len(a)
    if len(clusters) != n or (b is not None and len(b) != n):
        raise ValueError("statistics and clusters must align")
    if n == 0:
        return {"items": 0, "clusters": 0}
    a = np.asarray(a, dtype=float)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    d = int(inv.max()) + 1

    def per_cluster(stats: np.ndarray) -> np.ndarray:
        out = np.zeros((d, stats.shape[1]))
        np.add.at(out, inv, stats)
        return out

    out = {"items": n, "clusters": d, "chrf": {"point": chrf_of(a.sum(0))}}
    w = resample_weights(d, resamples, seed) if d >= 2 else None
    if w is not None:
        draws_a = np.array([chrf_of(r) for r in w @ per_cluster(a)])
        out["chrf"]["lower"], out["chrf"]["upper"] = _interval(draws_a)
    if b is not None:
        b = np.asarray(b, dtype=float)
        out["baseline"] = {"point": chrf_of(b.sum(0))}
        out["diff"] = {"point": out["chrf"]["point"] - out["baseline"]["point"]}
        if w is not None:
            draws_b = np.array([chrf_of(r) for r in w @ per_cluster(b)])
            out["baseline"]["lower"], out["baseline"]["upper"] = _interval(draws_b)
            out["diff"]["lower"], out["diff"]["upper"] = _interval(draws_a - draws_b)
    return out


def fmt(block: dict) -> str:
    if block.get("lower") is None:
        return f"{block['point']:.2f}"
    return f"{block['point']:.2f} [{block['lower']:.2f}, {block['upper']:.2f}]"
