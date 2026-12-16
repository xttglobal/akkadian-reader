# Verification record

Checked on 15 December 2026 from a fresh single-branch clone of the release commit, in a new Python 3.12.13
environment with only the pinned requirements (`requirements-verify.txt`: numpy 2.5.4, sacrebleu 2.6.0;
for the prompt check also transformers 5.22.2, tokenizers 0.23.3 and scipy 1.18.1, without torch).

## Contents

SHA-256 of the sorted list of SHA-256 sums of every tracked file except this one:
`ed71c3d3d5103f3aba5cf9265c7ae4864fd1e3dd43469fa399546349db2ecb9e`. To reproduce, at the repository root:

```sh
git ls-files -z | grep -zv '^VERIFY.md$' | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
```

The clone holds one commit and 52 files; no file contains a passage of the two withdrawn ORACC projects.

## Scores

`make verify`: 134 of 134 values in `eval/expected.json` reproduce from the shipped references and
predictions (tolerance 1e-6), 95 s on one core. These are every number in Tables 1 and 3–6 of the paper.

`python paper/experiments/split_tm.py` (Table 2) reproduces `paper/experiments/out/splits.json` byte for
byte. `python paper/experiments/examples.py` reproduces `paper/experiments/out/examples.json` byte for
byte, and `python paper/render.py` reproduces the paper's LaTeX source with every number in it;
`paper/build.sh` (Tectonic 0.17.0) builds `paper/paper.pdf` from it.

## Model inputs

`python -m eval.check_prompts --n 0` (every passage) rebuilt from the transliteration alone, through
retrieval, the dictionary, parallel selection, rendering and tokenisation, the recorded fingerprint (token ids,
length, output bound) of every input marked `rebuilds`: 11,962 of 11,962 development, 12,657 of 12,657 reserved
test and 131 of 131 expert-bar inputs; and the text Claude was given, byte for byte, for 337 of 337 sample
passages. The default sample (`make check-prompts`) gave the same result from the fresh clone.

The other 5,793 inputs depended on the 1,044 pool passages of the two withdrawn projects (5,219 of them
showed one as a parallel). With the full training pool, which this release does not redistribute, all
31,555 evaluated inputs of the scored projects rebuilt their recorded fingerprints exactly with this code.
With `data/withdrawn-ngrams.json.gz` as background, the shipped pool returns the evaluated top-1 neighbour
and score for all 31,430 such inputs whose top-1 neighbour was not itself withdrawn (without it, 27,440
differ).

## Adapter

`weights/SHA256SUMS` names the adapter that produced every prediction in `eval/data/`.
`adapter_model.safetensors` is byte-identical to the training run's. In `adapter_config.json` only
`base_model_name_or_path` (a local path on the training machine) and `revision` were set to the Hub id
`Qwen/Qwen3-4B-Base` and its pinned revision; neither loader reads them, and the decoding check below ran
with the original file.

## End-to-end decoding

On an RTX 5090 (vLLM 0.33.0, bf16, adapter applied unmerged, greedy), `python -m akkadian_reader translate
--engine vllm` with this adapter and the full training pool the predictions were made with translated 200
development passages drawn at random. 178 outputs are identical to the published predictions, 3 reached
their length bound as the published ones did, and chrF++ on the 200 passages is 61.19 against 61.33 for
the published predictions. Greedy decoding in vLLM is not bit-reproducible across batch compositions, so
the other 22 outputs differ in places.

## Source scan

No tracked file (text, gzipped data or the PDF's text) contains a machine name, an absolute path, an internal
version label or a to-do marker; the only matches of the scan's patterns are the English word "registry" in
ORACC translations and dictionary glosses.
