# Attribution

## ORACC

Every transliteration, translation and dictionary count in this repository comes from the **Open Richly
Annotated Cuneiform Corpus (ORACC)**, https://oracc.museum.upenn.edu/, and the projects below. The editions
are the work of their editors and translators, credited on each project's pages. The model was trained on
these editions' translations.

ORACC's default licence is Creative Commons Attribution-ShareAlike ("If you abide by this license you do
not need to ask permission for reusing Oracc material", ORACC's reuse page); projects may state other
terms. The last column gives each project's own statement as found on its pages on 14 December 2026.

Passages in this repository by source: **Pool**, the training passages and retrieval pool
(`data/pool.jsonl.gz`); **Test**, references in `eval/data/`; **Expert**, the second expert translations
of the expert bar.

| Project | Pool | Test | Expert | Licence stated by the project |
| --- | ---: | ---: | ---: | --- |
| [saao](https://oracc.museum.upenn.edu/saao/) State Archives of Assyria Online | 30,881 | 8,312 | 51 | CC BY-SA 3.0; editions republished with the permission of the authors and the Neo-Assyrian Text Corpus Project (see note) |
| [adsd](https://oracc.museum.upenn.edu/adsd/) Astronomical Diaries Digital | 15,679 | 4,851 | 7 | CC BY-SA 3.0 |
| [cams](https://oracc.museum.upenn.edu/cams/) Corpus of Ancient Mesopotamian Scholarship (gkab, barutu, tlab) | 12,435 | 2,605 | 30 | CC BY-SA 3.0 (gkab); none stated for barutu and tlab, so ORACC's default |
| [atae](https://oracc.museum.upenn.edu/atae/) Archival Texts of the Assyrian Empire | 11,323 | 3,038 | 82 | CC BY-SA 3.0 |
| [tcma](https://oracc.museum.upenn.edu/tcma/) Archival Texts of the Middle Assyrian Period | 10,344 | 2,677 | 1 | CC BY-SA 3.0 |
| [rinap](https://oracc.museum.upenn.edu/rinap/) Royal Inscriptions of the Neo-Assyrian Period | 5,927 | 618 | 1 | CC BY-SA 3.0 |
| [caspo](https://oracc.museum.upenn.edu/caspo/) Corpus of Akkadian Shuila-Prayers online (with akkpm) | 5,908 | 982 | 34 | none stated, so ORACC's default |
| [aemw](https://oracc.museum.upenn.edu/aemw/) Akkadian of the Eastern Mediterranean World | 5,332 | 1,478 | 1 | CC BY-SA 3.0 |
| [hbtin](https://oracc.museum.upenn.edu/hbtin/) Hellenistic Babylonia: Texts, Images, Names | 3,790 | 885 | 0 | CC BY-SA 4.0 |
| [blms](https://oracc.museum.upenn.edu/blms/) Bilinguals in Late Mesopotamian Scholarship | 3,651 | 948 | 0 | CC BY-SA 3.0 |
| [cmawro](https://oracc.museum.upenn.edu/cmawro/) Corpus of Mesopotamian Anti-witchcraft Rituals online | 2,590 | 636 | 0 | CC BY-SA 3.0 |
| [ccpo](https://oracc.museum.upenn.edu/ccpo/) Cuneiform Commentaries Project | 2,395 | 414 | 5 | CC BY-SA 3.0 |
| [ribo](https://oracc.museum.upenn.edu/ribo/) Royal Inscriptions of Babylonia online | 2,236 | 293 | 0 | CC BY-SA 3.0 |
| [babcity](https://oracc.museum.upenn.edu/babcity/) BabCity | 2,051 | 600 | 0 | CC BY-SA 3.0 |
| [asbp](https://oracc.museum.upenn.edu/asbp/) Ashurbanipal Library Project | 1,981 | 606 | 0 | CC BY-SA 3.0 |
| [riao](https://oracc.museum.upenn.edu/riao/) Royal Inscriptions of Assyria online | 1,741 | 473 | 0 | CC BY-SA 3.0 |
| [rimanum](https://oracc.museum.upenn.edu/rimanum/) Rīm-Anum Corpus: The House of Prisoners | 1,579 | 220 | 0 | none stated, so ORACC's default |
| [borsippa](https://oracc.museum.upenn.edu/borsippa/) Archival Texts of the Priests of Borsippa | 1,070 | 221 | 0 | CC BY-SA 3.0 |
| [ario](https://oracc.museum.upenn.edu/ario/) Achaemenid Royal Inscriptions online | 357 | 72 | 0 | CC BY-SA 3.0 |
| [urap](https://oracc.museum.upenn.edu/urap/) Ur Regional Archaeology Project: Tell Khaiber | 333 | 65 | 0 | CC BY 4.0 |
| [balt](https://oracc.museum.upenn.edu/balt/) Babylonian Administrative and Legal Texts | 302 | 95 | 0 | CC BY-SA 3.0 |
| [glass](https://oracc.museum.upenn.edu/glass/) Corpus of Glass Technological Texts | 216 | 78 | 0 | none stated, so ORACC's default |
| [suhu](https://oracc.museum.upenn.edu/suhu/) The Inscriptions of Suhu online | 215 | 47 | 0 | CC BY-SA 3.0 |
| [nere](https://oracc.museum.upenn.edu/nere/) Near Eastern Royal Epics | 162 | 0 | 0 | CC BY-SA 3.0 |
| [btto](https://oracc.museum.upenn.edu/btto/) Babylonian Topographical Texts online | 127 | 99 | 0 | CC BY-SA 3.0 |
| [obta](https://oracc.museum.upenn.edu/obta/) Old Babylonian Tabular Accounts | 81 | 39 | 0 | CC BY-SA 2.0 (texts and catalogue) |
| **Total** | **122,706** | **30,352** | **212** | |

- **SAAo.** ORACC's reuse page says that projects which reuse previously published material, "especially
  those like SAAo", may have different terms. The SAAo site releases its content under CC BY-SA 3.0, and
  says the State Archives of Assyria editions were put online with the permission of the authors and the
  Neo-Assyrian Text Corpus Project.
- **Withdrawn projects.** *Akkadian Love Literature* (akklove, part of SEAL) and the *Corpus of Seal
  Inscriptions of the Kassite Period* (csik) show a copyright line on their pages and no open licence. The
  adapter was trained with their 1,044 training passages and retrieved from them when it was evaluated, but
  their text is in no file here and their held-out passages are in no scored set.
  `data/withdrawn-ngrams.json.gz` holds only the document frequencies, over their training passages, of the
  character 3- to 5-grams that also occur in shipped text, so that the shipped pool reproduces the retrieval
  weights the model was evaluated with. The dictionary's counts include their lemmatisation; the word forms
  attested only in their passages are removed from it.
- **Passage ids.** Each passage carries its ORACC document id (`oracc:<project>:<text id>`), so every
  translation in `data/` and `eval/data/` can be traced to its edition.
- **Older expert.** `eval/data/older-expert.jsonl.gz` holds, for 359 State Archives of Assyria letters, only
  the chrF++ statistics of L. Waterman's translations (*Royal Correspondence of the Assyrian Empire*,
  1930–36) against the SAAo edition, not the translations.

## Base model

[Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) by the Qwen team, Alibaba Cloud, revision
`906bfd4b4dc7f14ee4320094d8b41684abff8539`, Apache License 2.0.

## Translations by Claude

15,020 of the adapter's training targets are English translations by Claude Opus 5.5 (Anthropic) of ORACC
passages that have no English translation there; they are not released. The Claude rows in
`eval/data/dev_eval.jsonl.gz` are also Claude Opus 5.5 outputs.

## Comparison systems

- **Translation memory:** the translation of the most similar training passage (this repository's retrieval).
- **Adapted CNN:** the Akkademia model (Gutherz et al., 2023, *PNAS Nexus*), adapted to this corpus.
- **ByT5-base** (Xue et al., 2022): fine-tuned for this work on the training passages.
- **Claude Opus 5.5** (Anthropic): translations of a 500-passage development sample, of which the 466 in a
  scored set are in `eval/data/dev_eval.jsonl.gz`.

## Software

sacrebleu (chrF++), numpy, scipy, Hugging Face transformers and PEFT, vLLM.
