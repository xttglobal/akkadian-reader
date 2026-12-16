PYTHON ?= python3

.PHONY: verify verify-quick check-prompts report splits paper

# Re-score every shipped prediction and compare with the published values (eval/expected.json).
verify:
	$(PYTHON) -m eval.verify

verify-quick:
	$(PYTHON) -m eval.verify --quick

# Rebuild model inputs from the transliteration and compare with the fingerprints recorded at decoding
# (needs: pip install -e '.[infer]'; downloads the Qwen3 tokenizer).
check-prompts:
	$(PYTHON) -m eval.check_prompts

# Recompute every published value from eval/data (writes eval/expected.json, eval/results.md and
# akkadian_reader/bands.json).
report:
	$(PYTHON) -m eval.report

# The random-split experiment (paper Table 2), about 10 minutes on one core.
splits:
	$(PYTHON) paper/experiments/split_tm.py paper/experiments/out

# The paper (needs Tectonic 0.17; set TECTONIC if it is not on PATH).
paper:
	PYTHON=$(PYTHON) sh paper/build.sh
