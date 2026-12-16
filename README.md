# Akkadian Reader

Paper: *A cluster-disjoint benchmark for Akkadian–English translation, and an open 4B reader*
([doi:10.5281/zenodo.25284139](https://doi.org/10.5281/zenodo.25284139)).

Julius Chandler, XTT. The model, results and code in the paper and in this repository were produced by AI
systems in research directed by the author at XTT.

Akkadian Reader translates transliterated Akkadian cuneiform into English. It is
[Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) with a LoRA adapter, trained on the English
translations of the ORACC editions and on Claude's translations of untranslated ORACC passages. For each
passage it is shown the most similar translated passages from its training data and dictionary entries for
the passage's words. With every translation it reports how similar its nearest training passage was, which
tells you how far to trust the line.

This repository also holds the benchmark it was measured on. The test passages come from documents
disjoint from training by evidence cluster (witnesses, duplicates, joins and copies of one text), not
split at random. It includes every system's predictions, the scorer, and `make verify`, which recomputes
every published number.

## Results

Corpus chrF++ against the edition's translation, with 95% intervals from a bootstrap over evidence
clusters.

| | Passages | chrF++ |
| --- | ---: | --- |
| Reserved test, Akkadian Reader | 14,496 | **61.48 [59.13, 63.75]** |
| Reserved test, translation memory | 14,496 | 33.74 [31.79, 35.52] |
| Reserved test, novel passages (no close parallel in training), reader | 3,578 | 46.43 [44.69, 48.16] |
| Development, ByT5-base fine-tuned on the same data | 13,948 | 58.76 (reader minus it +2.90 [2.38, 3.50]) |
| Second modern expert translation of the same text | 205 pairs | 51.73 [48.92, 55.45] (reader 65.21 [60.50, 70.72]) |

- **Random splits overstate scores.** On one pool, a translation memory scores 34.07 under this
  benchmark's split and 49.00 under random passage splits.
- **The reader matches the edition's wording where it has seen similar text.** Its lead over the second
  expert is +16.57 [12.34, 20.74] on pairs with close parallels in training and +0.33 [−4.50, 9.27] on the
  7 novel pairs. That is closeness to one reference, not expert quality, and no human
  judgement of the translations has been made.

Full tables: [eval/results.md](eval/results.md) and the paper ([paper/paper.pdf](paper/paper.pdf)).

## Use

Python 3.12 or later, from a checkout of this repository.

```
pip install -e '.[infer]'            # torch, transformers, peft, scipy
gh release download v1.0.0 -R xttglobal/akkadian-reader -p 'adapter_*' -D weights   # the adapter (132 MB)
python -m akkadian_reader translate --input passages.jsonl --output out.jsonl --adapter weights
python -m akkadian_reader prompt --input passages.jsonl     # show the model input only
```

Without the GitHub CLI, download the two adapter files from the [release page](https://github.com/xttglobal/akkadian-reader/releases/tag/v1.0.0) into
`weights/`; [weights/README.md](weights/README.md) has their hashes.

`passages.jsonl` has one JSON object per line, at its simplest
`{"id": "x1", "text": "a-na LUGAL be-li₂-ia\nARAD-ka", "language": "akk-x-neoass"}`:
ORACC-style transliteration, one line of the tablet per line. The richer form, with line labels and the
text's project, genre, period and provenience, is the one in `eval/data/inputs-*.jsonl.gz`. The first run
downloads the base model (about 8 GB) at a pinned revision. A GPU is needed in practice; `--engine vllm`
(`pip install -e '.[vllm]'`) uses the engine the published predictions were made with (vLLM 0.33.0, bf16,
adapter unmerged). The default transformers path decodes greedily from the same input, and its text can
differ in places.

Each output line holds `translation`, `status` (`hit_bound` if the output reached its length bound),
`nearest` (the similarity of the most similar training passage), its `band`, and `band_chrf`, the score
this model reached on reserved test passages of that band:

| Band | Nearest training passage | Test passages | chrF++ |
| --- | --- | ---: | --- |
| 1 | < 0.378 | 3,741 | 46.44 [44.77, 48.11] |
| 2 | 0.378–0.540 | 3,855 | 63.13 [61.05, 65.21] |
| 3 | 0.540–0.744 | 3,667 | 77.28 [75.24, 79.20] |
| 4 | ≥ 0.744 | 2,957 | 83.00 [81.56, 84.27] |
| 0 | none | 276 | 79.88 [69.71, 88.05] |

Band 4 output is usually close to what an editor wrote; band 1 output is a draft to check. Band 0 (no
training passage shares a character n-gram) is mostly very short or broken lines.

## The benchmark

`data/pool.jsonl.gz` holds the 122,706 training passages with their translations, documents and
evidence clusters. `eval/data/` holds the development set (13,948 primary passages), the reserved test
(14,496) and the expert bar (205 pairs): references, the inputs, set membership, the novel flag,
the similarity band, period and genre, and every system's output. To score your own system:

```
python -m eval.submit --split reserved_test --predictions my.jsonl
```

It prints chrF++ with intervals overall, on novel passages and by band, paired with this reader.

## Checking the results

```
pip install -r requirements-verify.txt   # numpy 2.5.4, sacrebleu 2.6.0
make verify                              # python -m eval.verify, about 2 minutes
make check-prompts                       # rebuild the model inputs (needs '.[infer]' and the tokenizer)
```

`eval.verify` recomputes every value in `eval/expected.json` from the shipped references and predictions,
including every number in Tables 1 and 3–6 of the paper, and fails if any differs by more than 1e-6
(`make splits` recomputes Table 2; Table 7's training-time ablations are not in the release). `eval.check_prompts` rebuilds the model's input from the transliteration alone
(retrieval, dictionary, selection, rendering, tokenisation) and compares it with the fingerprint recorded
when each prediction was made. [VERIFY.md](VERIFY.md) records the runs. `paper/build.sh` rebuilds the
paper from these results.

## Training data

The adapter was trained for two epochs on two kinds of passage:

- **123,384 of the training split's 123,750 passages of ORACC transliteration with their editions'
  English translations** (the other 366 were not used as training targets), mostly first-millennium BCE: of
  the 122,706 shipped in `data/pool.jsonl.gz`, 50.4% are Neo-Assyrian, 2.0%
  Old Babylonian and 0.1% Old Assyrian ([ATTRIBUTION.md](ATTRIBUTION.md)).
- **15,020 untranslated ORACC passages translated by Claude Opus 5.5**, from documents outside every
  held-out cluster; these translations are not released. At full data they added +0.60 [−0.16, 1.36] chrF++
  on the tuning split (the training code also changed between the two runs), not a measurable gain; the
  reader is in part a student of Claude.

Two ORACC projects whose pages show a copyright line and no open licence (akklove, csik) were in the training
data and the retrieval pool when the model was evaluated. Their text is not redistributed and their held-out
passages are in no scored set. `data/withdrawn-ngrams.json.gz` holds only their aggregate counts of the
character n-grams that also occur in shipped text, so the shipped pool gets the retrieval weights the model
was evaluated with; the dictionary's counts include their lemmatisation, without the word forms attested
only in their passages. 24,750 of the
30,543 evaluation inputs rebuild exactly from the shipped data; the others depended on the withdrawn
passages (5,219 showed one as a parallel). The scores are those of the evaluated system,
with them in its pool; the released pool lacks those 1,044 passages.

## Limitations

- **Transliteration only.** It does not read photographs or Unicode cuneiform, and it expects ORACC's
  transliteration conventions.
- **Best where it has seen similar text.** Novel passages score 46.43 against
  61.48 overall. Parallels are shown in the prompt, and the model can copy their wording where it
  does not fit.
- **One reference, automatic metric.** chrF++ against one edition rewards that edition's wording; two
  modern experts agree at 51.73 [48.92, 55.45].
- **Broken text.** Outputs for damaged passages can contain restorations the source does not support.
- **Not an edition.** Use it as a reading aid that a specialist checks.

## Licence

Code (`akkadian_reader/`, `eval/*.py`, the paper's scripts): Apache 2.0, see [LICENSE](LICENSE). Data
(`data/`, `eval/data/`), adapter weights and the paper, which quotes ORACC passages: CC BY-SA 4.0, see
[LICENSE-DATA.md](LICENSE-DATA.md); keep the attribution in [ATTRIBUTION.md](ATTRIBUTION.md). The base
model, Qwen3-4B-Base, is Apache 2.0.

## Citation

See [CITATION.cff](CITATION.cff). Please also cite ORACC and the projects whose editions you rely on.
