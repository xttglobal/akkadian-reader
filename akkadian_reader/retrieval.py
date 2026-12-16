"""Retrieval of parallel passages: character 3- to 5-gram TF-IDF over the pool, cosine similarity.

Index side: sublinear term frequency, smoothed idf ``log((1 + N) / (1 + df)) + 1``, rows
l2-normalised (float32). Query side: the same weights in float64, with n-grams the pool has never
seen kept in the query norm (idf of a term in no document), then l2-normalised.

Search is two-stage: the pool is first scored on its rare n-grams only (document frequency at most
2% of the pool); the best 256 rows are rescored exactly. A query with fewer than ``k`` rare-feature
candidates is scored exactly against the whole pool. Returned scores are always exact cosines;
ties are broken by the lower pool row.

This reproduces the retrieval the model was evaluated with, operation for operation (float32
rounding included), so on the same pool and library versions it returns the same neighbours.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from . import normalise as nz

LO, HI = 3, 5
MAX_DF_SHARE = 0.02
CANDIDATES = 256


def _ngrams(norm: str) -> list[str]:
    return nz.char_ngrams(norm, LO, HI) if norm else []


def _counts(texts: Sequence[str], vocab: dict[str, int], grow: bool, unseen: list | None = None):
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for norm in texts:
        row: dict[int, int] = {}
        missing: dict[str, int] = {}
        for g in _ngrams(norm):
            j = vocab.get(g)
            if j is None:
                if not grow:
                    missing[g] = missing.get(g, 0) + 1
                    continue
                j = vocab[g] = len(vocab)
            row[j] = row.get(j, 0) + 1
        if unseen is not None:
            unseen.append(list(missing.values()))
        indices.extend(row.keys())
        data.extend(row.values())
        indptr.append(len(indices))
    return sparse.csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int64),
                              np.asarray(indptr, dtype=np.int64)), shape=(len(texts), len(vocab)))


def _l2(m: sparse.csr_matrix) -> sparse.csr_matrix:
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sparse.csr_matrix(sparse.diags(1.0 / norms).dot(m), dtype=np.float32)


def _select(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k`` rows by score, best first, scores > 0; ties by the lower row."""
    n = scores.shape[0]
    kk = min(k, n)
    if kk == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    part = np.argpartition(-scores, kk - 1)[:kk] if kk < n else np.arange(n)
    order = part[np.lexsort((part, -scores[part]))]
    order = order[scores[order] > 0]
    return order.astype(np.int64), scores[order].astype(np.float32)


class Index:
    """TF-IDF index over normalised pool texts (in pool order).

    ``background`` ({"passages": m, "df": {n-gram: document frequency}}) adds m passages to the document
    frequencies and the passage count without adding them as rows: they shape every weight but are never
    returned. The release ships the pool without two ORACC projects whose text it does not redistribute,
    and their n-gram document frequencies as background (data/withdrawn-ngrams.json.gz), so the shipped
    pool gets the weights the model was evaluated with.
    """

    def __init__(self, texts: Sequence[str], background: dict | None = None):
        self.vocab: dict[str, int] = {}
        tf = _counts(texts, self.vocab, grow=True)
        extra = background["df"] if background else {}
        for g in sorted(extra):
            if g not in self.vocab:
                self.vocab[g] = len(self.vocab)
        tf = sparse.csr_matrix(tf, shape=(len(texts), len(self.vocab)))
        self.n_docs = n = tf.shape[0] + (int(background["passages"]) if background else 0)
        self.df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.int64)
        for g, c in extra.items():
            self.df[self.vocab[g]] += int(c)
        idf = (np.log((1 + n) / (1 + self.df)) + 1.0).astype(np.float32)
        w = tf.copy().astype(np.float32)
        w.data = (1.0 + np.log(w.data)) * idf[w.indices]
        self.matrix = sparse.csr_matrix(_l2(w))
        self.matrix_t = sparse.csr_matrix(self.matrix.T)
        rare = self.df <= max(1, int(MAX_DF_SHARE * n))
        r = self.matrix.copy()
        r.data = np.where(rare[r.indices], r.data, 0).astype(r.data.dtype)
        r.eliminate_zeros()
        self.rare_t = sparse.csr_matrix(r.T)

    def queries(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Query vectors for normalised texts."""
        unseen: list = []
        tf = _counts(texts, self.vocab, grow=False, unseen=unseen)
        tf = sparse.csr_matrix(tf, shape=(len(texts), len(self.vocab)))
        tf.sort_indices()
        m = tf.shape[0]
        df_q = self.df[tf.indices].astype(np.float64)
        n_q = np.full(m, float(self.n_docs))
        n_per = np.repeat(n_q, np.diff(tf.indptr))
        q = tf.copy().astype(np.float64)
        q.data = (1.0 + np.log(q.data)) * (np.log((1 + n_per) / (1 + df_q)) + 1.0)
        sq = np.asarray(q.multiply(q).sum(axis=1)).ravel()
        for r, counts in enumerate(unseen):
            if counts:
                idf0 = np.log(1 + n_q[r]) + 1.0
                sq[r] += float(sum(((1.0 + np.log(c)) * idf0) ** 2 for c in counts))
        norms = np.sqrt(sq)
        norms[norms == 0] = 1.0
        return sparse.csr_matrix(sparse.diags(1.0 / norms) @ q, dtype=np.float32)

    def search(self, texts: Sequence[str], k: int = 256) -> list[list[tuple[int, float]]]:
        """Per raw source text: [(pool row, score)], best first, at most ``k``, scores > 0.

        Scores are rounded to 6 decimals and capped at 1.0, as recorded in the evaluation inputs.
        """
        q = self.queries([nz.normalise(t) for t in texts])
        out = []
        for r in range(q.shape[0]):
            qr = q[r]
            cand, _ = _select((qr @ self.rare_t).toarray().ravel(), CANDIDATES)
            if len(cand) < k:
                idx, sc = _select((qr @ self.matrix_t).toarray().ravel(), k)
            else:
                exact = (self.matrix[cand] @ qr.T).toarray().ravel()
                sub, sc = _select(exact, k)
                idx = cand[sub]
                order = np.lexsort((idx, -sc))
                idx, sc = idx[order], sc[order]
            out.append([(int(i), round(min(float(s), 1.0), 6)) for i, s in zip(idx, sc) if s > 0])
        return out
