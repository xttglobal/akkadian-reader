# Adapter weights

The LoRA adapter is attached to the repository's GitHub release ([v1.0.0](https://github.com/xttglobal/akkadian-reader/releases/tag/v1.0.0))
rather than committed. Put its two files in this directory:

```
gh release download v1.0.0 -R xttglobal/akkadian-reader -p 'adapter_*' -D weights
```

or download them from the release page. Check them before use:

```
cd weights && sha256sum -c SHA256SUMS
```

| File | SHA-256 |
| --- | --- |
| `adapter_model.safetensors` | `814cfd9633d76e6f7dd9dc49a531c9dbcf3fe04cd614e8e5566854f5963600c2` |
| `adapter_config.json` | `38b250a9bc4f5b75eec381670e8a9e3056170bb2ea9a30eb27ee3522bfaf4e6b` |

These are the hashes of the adapter that produced every prediction in `eval/data/`. A file with a different
hash is a different model, and the published numbers do not apply to it. The same files are archived with
the paper on Zenodo. In `adapter_config.json`, `base_model_name_or_path` and `revision` name the base model
on the Hub; as saved by training they held a local path, which neither loader reads (both load the base
model at the pinned revision themselves).

- Base model: `Qwen/Qwen3-4B-Base` at revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`.
- LoRA rank 16, alpha 32, dropout 0, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and
  `down_proj` (33,030,144 trainable parameters).
- Trained for two epochs on the training data described in the main README (123,384 editor-translated and
  15,020 Claude-translated passages): one epoch at learning rate 8e-4 (seed 0), then a second epoch from that
  adapter at 4e-4 (seed 1), 4,326 steps of 32 passages each. This is the checkpoint at step 4,326 of the
  second epoch. Training prompts held up to 1,536 tokens of parallels; at inference they fill 6,000.
- The published predictions were decoded greedily in bf16 with vLLM 0.33.0, the adapter applied unmerged.
- Licence: CC BY-SA 4.0 ([LICENSE-DATA.md](../LICENSE-DATA.md)); the base model is Apache 2.0.
