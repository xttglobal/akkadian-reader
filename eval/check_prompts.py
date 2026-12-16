"""Check that the shipped prompt builder reproduces the model inputs the shipped predictions came from.

    python -m eval.check_prompts            # 200 passages per test set, and the Claude sample
    python -m eval.check_prompts --n 0      # every passage (about 30,000; slow)

For each checked passage the full input path runs from the transliteration and metadata alone:
retrieval of parallels from the pool, dictionary lookup, parallel selection within the 6,000-token
budget, rendering and tokenisation. The result is compared with the fingerprint recorded when the
prediction was made (``expect`` in eval/data/inputs-*.jsonl.gz): the SHA-256 of the prompt's token ids,
its length and the output bound. For the Claude sample, the prompt text is also compared byte for byte
(by SHA-256) with the text Claude was given.

When the model was evaluated, its pool also held 1,044 passages of two ORACC projects whose text this
release does not redistribute (ATTRIBUTION.md). Their n-gram counts ship as the index's background, so
retrieval weights are as evaluated, but an input that showed one of them as a parallel
(``withdrawn_parallels``) cannot be rebuilt, and in some others their absence changes which lower-ranked
parallels are chosen (the candidate search, or float32 order in the index). Each input says whether the
shipped data rebuild it (``rebuilds``, measured when the release was made; with the full pool every input
rebuilds, see VERIFY.md). Every input marked ``rebuilds`` must match exactly; the rest are counted.

Needs the inference dependencies and the Qwen3-4B-Base tokenizer (downloaded from the Hugging Face Hub
at the pinned revision, about 11 MB, or ``--tokenizer PATH``).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

from akkadian_reader.reader import Reader, Tokens, ids_sha256, passage_from_row

DATA = Path(__file__).resolve().parent / "data"


def rows(name: str) -> list[dict]:
    with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def sample(rs: list[dict], n: int) -> list[dict]:
    if n <= 0 or n >= len(rs):
        return rs
    return sorted(rs, key=lambda r: hashlib.sha256(("sample:" + r["id"]).encode()).hexdigest())[:n]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n", type=int, default=200, help="passages per test set (0 = all)")
    p.add_argument("--tokenizer", default=None, help="local tokenizer path (default: pinned Hub revision)")
    a = p.parse_args(argv)
    t0 = time.time()
    reader = Reader(Tokens.load(a.tokenizer) if a.tokenizer else Tokens.load())
    print(f"pool {len(reader.pool)} passages (+{reader.index.n_docs - len(reader.pool)} as background), "
          f"index ready in {time.time() - t0:.0f} s")
    failures = 0
    inputs = {s: rows(f"inputs-{s}.jsonl.gz") for s in ("dev_eval", "reserved_test", "bar")}
    for split, rs in inputs.items():
        checked = sample(rs, a.n)
        flagged = [r for r in checked if not r.get("rebuilds")]
        bad = []
        for r in checked:
            if not r.get("rebuilds"):
                continue
            pr = reader.prepare(passage_from_row(r))
            got = {"prompt_ids_sha256": ids_sha256(pr.ids), "prompt_tokens": len(pr.ids), "row_bound": pr.bound}
            diff = [k for k in r["expect"] if got[k] != r["expect"][k]]
            if diff:
                bad.append((r["id"], diff))
        failures += len(bad)
        n_ok = len(checked) - len(flagged)
        print(f"{split:<14s} {n_ok - len(bad)} of {n_ok} prompts identical (token ids, length, bound); "
              f"{len(flagged)} depended on the withdrawn passages and are not rebuilt")
        for u, d in bad[:10]:
            print(f"   differs: {u} {d}")
    dev = {r["id"]: r for r in inputs["dev_eval"]}
    claude = [r for r in rows("prompt-texts-claude-wide.jsonl.gz") if r.get("rebuilds")]
    bad = [r["id"] for r in claude if hashlib.sha256(
        reader.prepare(passage_from_row(dev[r["id"]])).prompt.encode("utf-8")).hexdigest() != r["prompt_text_sha256"]]
    failures += len(bad)
    print(f"{'claude_wide':<14s} {len(claude) - len(bad)} of {len(claude)} prompt texts byte-identical to Claude's input")
    for u in bad[:10]:
        print(f"   differs: {u}")
    print(f"{time.time() - t0:.0f} s; {'all identical' if not failures else f'{failures} differ'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
