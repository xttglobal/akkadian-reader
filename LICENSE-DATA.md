# Data and weights licence

The data in `data/` and `eval/data/`, the adapter weights and the paper (`paper/paper.pdf`,
`paper/paper.tex`, `paper/experiments/out/examples.json`) are released under the **Creative Commons
Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0)**:
https://creativecommons.org/licenses/by-sa/4.0/legalcode

The data are derived from the Open Richly Annotated Cuneiform Corpus (ORACC) and its projects:
transliterations, the editions' English translations, a dictionary of word forms counted from the
editions' lemmatisation, and second expert translations from the editions used as a comparison. Most
ORACC projects publish under CC BY-SA 3.0, which allows adaptations under a later version with the same
elements; HBTIN uses CC BY-SA 4.0, URAP CC BY 4.0, OBTA CC BY-SA 2.0, and projects that state no licence
fall under ORACC's default, Creative Commons Attribution-ShareAlike. The credits and each project's
stated terms are in [ATTRIBUTION.md](ATTRIBUTION.md). Any reuse must keep that attribution and share
adaptations under the same licence.

**Changes made to the ORACC material.** Transliterations and translations were segmented into passages (the
lines an edition translates as one segment) and aligned with each other; transliterations were normalised
for retrieval; passages were grouped into evidence clusters, split into training and held-out sets and
screened; word-form counts were taken from the lemmatisation; metadata (period, genre) were joined from
the catalogues. The text of two projects whose pages show a copyright line and no open licence (akklove,
csik) is not included: `data/withdrawn-ngrams.json.gz` holds only aggregate counts of character n-grams
that also occur in the shipped text, and the dictionary's counts include those projects' lemmatisation,
without the word forms attested only in their passages.

The data also hold outputs that are not ORACC text: this model's predictions, Claude Opus 5.5's
translations of a development sample (466 passages in a scored set), and the outputs of the comparison
systems (a translation memory, an adapted Akkademia CNN and a ByT5 model fine-tuned for this work). They are
released under the same licence as far as any rights in them exist.

The code (`akkadian_reader/`, `eval/*.py`, `paper/*.py`, `paper/experiments/*.py`, `Makefile`) is under the
Apache License 2.0 ([LICENSE](LICENSE)). The base model, Qwen3-4B-Base, is under the Apache License 2.0
from its authors.
