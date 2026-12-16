# Evaluation data and code

The files in `data/` are gzipped JSON lines.

## Scored items

`reserved.jsonl.gz` (reserved test), `dev_eval.jsonl.gz` (development) and `bar.jsonl.gz` (expert bar)
hold one scored item per line:

| Field | Meaning |
| --- | --- |
| `id` | passage id (`translation-unit:…`); for the expert bar, a pair id `bar-mm:<passage>\|<other edition's passage>` |
| `units` | bar only: the passage the pair scores |
| `document` | ORACC document id, `oracc:<project>:<text id>` |
| `cluster` | evidence cluster (related documents); intervals resample these |
| `sets` | `primary` and/or `broad` (see the paper, §1; `broad` is not a superset of `primary`) |
| `novel`, `similarity` | the novel flag, and the band of the most similar training passage's retrieval score (`<0.378`, `0.378-0.540`, `0.540-0.744`, `>=0.744`, `no_neighbour`) |
| `period`, `genre` | the text's period and catalogue genre, where ORACC gives them |
| `ref` | the edition's translation (the reference) |
| `reader` | this model's output (`""` if it produced none) |
| `tm`, `cnn`, `byt5_here` | the translation memory, the adapted Akkademia CNN, ByT5-base fine-tuned here (`""`: no output, scored as empty; the CNN has none for 809 primary development passages) |
| `claude_bare`, `claude_context`, `claude_wide` | development, Claude sample only: Claude Opus 5.5 from the transliteration alone, with a 1,536-token context, and with the reader's own input |
| `samples` | development only: `["claude"]` for passages in the Claude sample |
| `cnn_clean` | development only: the passage is not in the CNN's own training text |
| `pairing` | bar only: the two ORACC projects whose translations are paired |
| `expert` | bar only: the second edition's translation of the same passage |

`older-expert.jsonl.gz` holds, for 359 letters, only the chrF++ sufficient statistics (`stats`) of L.
Waterman's translations (*Royal Correspondence of the Assyrian Empire*, 1930–36) against the State
Archives of Assyria edition, with `document`, `cluster`, `sets` and `novel`; the translations themselves are
not redistributed.

## Model inputs

`inputs-*.jsonl.gz` hold what the model is given for each passage: transliteration lines with labels and
languages, and the text's project, genre, period and provenience. Each line also has:

- `expect`: the prompt length, the SHA-256 of the prompt's token ids and the output bound, recorded when the
  prediction was made;
- `withdrawn_parallels`: the evaluated prompt showed a passage from one of the two withdrawn projects;
- `rebuilds`: the shipped pool and dictionary rebuild the evaluated prompt exactly (`python -m
  eval.check_prompts` requires it).

`prompt-texts-claude-wide.jsonl.gz` has the SHA-256 of the prompt text given to Claude with the reader's
input, for the 466 sample passages in a scored set, with the same two flags. (The sample was 500
passages; the others are in no scored set or come from the withdrawn projects.)

## Code

| Module | |
| --- | --- |
| `score.py` | chrF++ and the cluster bootstrap |
| `checks.py` | what a reported number is (split, set, subset, system) |
| `report.py` | computes every reported number into `expected.json`, `results.md` and `../akkadian_reader/bands.json` |
| `verify.py` | recomputes them and compares |
| `submit.py` | scores your own system's predictions on the benchmark |
| `check_prompts.py` | rebuilds the model inputs and compares them with `expect` |
