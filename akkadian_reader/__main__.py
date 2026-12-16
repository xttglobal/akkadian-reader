"""Command line.

    python -m akkadian_reader prompt  --input passages.jsonl            # print the model input
    python -m akkadian_reader translate --input passages.jsonl --adapter weights/ [--engine vllm]

Input: JSON lines, one passage per line, either {"id", "text"} (one source line per text line) or
{"id", "source_lines": [{"label", "text", "language"}], "project", "languages", "genre", "period",
"provenience"} (the format of eval/data/inputs-*.jsonl.gz). Output: JSON lines {"id", "translation",
"status"}.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys


def _rows(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv=None) -> int:
    from .reader import Reader, Tokens, passage_from_row
    p = argparse.ArgumentParser(prog="akkadian_reader", description="Akkadian transliteration to English")
    p.add_argument("command", choices=("prompt", "translate"))
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="-")
    p.add_argument("--adapter", default="weights")
    p.add_argument("--base", default=None, help="base model id or local path (default: the pinned Qwen3-4B-Base)")
    p.add_argument("--engine", choices=("transformers", "vllm"), default="transformers")
    p.add_argument("--device", default=None, help="transformers: cpu or cuda (default: cuda if available)")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)

    tokens = Tokens.load(a.base) if a.base else Tokens.load()
    reader = Reader(tokens)
    rows = list(_rows(a.input))[:a.limit]
    out = sys.stdout if a.output == "-" else open(a.output, "w", encoding="utf-8")
    prepared = [reader.prepare(passage_from_row(r)) for r in rows]
    if a.command == "prompt":
        for r, pr in zip(rows, prepared):
            out.write(f"### {r.get('id')} ({len(pr.ids)} tokens, output bound {pr.bound})\n{pr.prompt}\n")
        if out is not sys.stdout:
            out.close()
        return 0
    kw = {"base": a.base} if a.base else {}
    if a.engine == "vllm":
        from .decode import VLLMDecoder
        outs = VLLMDecoder(a.adapter, **kw).generate_many(prepared, tokens)
    else:
        from .decode import TransformersDecoder
        dec = TransformersDecoder(a.adapter, device=a.device, **kw)
        outs = [dec.generate(pr, tokens) for pr in prepared]
    from .bands import describe
    for r, pr, o in zip(rows, prepared, outs):
        out.write(json.dumps({"id": r.get("id"), "translation": o.translation, "status": o.status,
                              **describe(pr.nearest)}, ensure_ascii=False) + "\n")
    if out is not sys.stdout:
        out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
