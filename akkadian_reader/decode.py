"""Greedy decoding with the base model and the LoRA adapter.

The evaluated predictions were decoded with vLLM (bf16, adapter applied unmerged, temperature 0, one
sequence, stop only at the tokenizer's end-of-text token, ``max_tokens`` = the row's bound). The
transformers path below decodes the same way on CPU or GPU; batched or reduced-precision decoding can
change a small share of outputs (greedy ties and rounding), so it reproduces the predictions closely,
not bit for bit.

Output handling: generation stops at end of text; the text before it, stripped, is the translation.
A special token, an empty text or a line starting with ``#``/``##`` makes the output malformed
(translation None). An output that reaches its bound without end of text is kept and marked
``hit_bound``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import prompt as P
from .reader import BASE_MODEL, BASE_REVISION, Prepared, Tokens


@dataclass
class Output:
    translation: str | None
    status: str
    raw: str
    new_tokens: int


def parse(ids: list[int], tokens: Tokens, bound: int) -> Output:
    own = list(ids)[:bound]
    if tokens.eos_id in own:
        cut = own.index(tokens.eos_id)
        content, n, ended = own[:cut], cut + 1, True
    else:
        content, n, ended = own, len(own), False
    raw = tokens.decode(content)
    if tokens.special.intersection(content):
        return Output(None, "special_token", raw, n)
    tr, status = P.parse_output(raw)
    if not ended:
        return Output(tr, "hit_bound" if status == "ok" else f"hit_bound_{status}", raw, n)
    return Output(tr, status, raw, n)


class TransformersDecoder:
    def __init__(self, adapter: str, base: str = BASE_MODEL, revision: str | None = BASE_REVISION,
                 device: str | None = None, dtype: str = "auto"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            dt = torch.bfloat16 if self.device != "cpu" else torch.float32
        else:
            dt = getattr(torch, dtype)
        kw = {"revision": revision} if revision and not Path(base).exists() else {}
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dt, **kw)
        self.model = PeftModel.from_pretrained(model, adapter).to(self.device).eval()

    def generate(self, prepared: Prepared, tokens: Tokens) -> Output:
        torch = self.torch
        ids = torch.tensor([prepared.ids], device=self.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      num_beams=1, max_new_tokens=prepared.bound, eos_token_id=tokens.eos_id,
                                      pad_token_id=tokens.eos_id, temperature=None, top_p=None, top_k=None)
        return parse(out[0, ids.shape[1]:].tolist(), tokens, prepared.bound)


class VLLMDecoder:
    """The engine the evaluated predictions were made with (GPU)."""

    def __init__(self, adapter: str, base: str = BASE_MODEL, revision: str | None = BASE_REVISION,
                 max_model_len: int = 8192, gpu_memory_utilization: float = 0.72):
        import json
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.lora.request import LoRARequest
        r = int(json.loads((Path(adapter) / "adapter_config.json").read_text())["r"])
        self._sp, self._tp = SamplingParams, TokensPrompt
        if Path(base).exists():
            revision = None
        self.llm = LLM(model=base, tokenizer=base, revision=revision, tokenizer_revision=revision, dtype="bfloat16",
                       seed=0, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       enable_lora=True, max_loras=1, max_lora_rank=r, generation_config="vllm")
        self.lora = LoRARequest("reader", 1, str(adapter))

    def generate_many(self, prepared: list[Prepared], tokens: Tokens) -> list[Output]:
        prompts = [self._tp(prompt_token_ids=p.ids) for p in prepared]
        params = [self._sp(temperature=0.0, n=1, max_tokens=p.bound, stop_token_ids=[tokens.eos_id],
                           ignore_eos=False, skip_special_tokens=False, detokenize=False) for p in prepared]
        outs = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=False)
        res = []
        for p, o in zip(prepared, outs):
            c = o.outputs[0]
            ids = list(c.token_ids)
            if c.finish_reason == "stop" and (not ids or ids[-1] != tokens.eos_id):
                ids.append(tokens.eos_id)
            res.append(parse(ids, tokens, p.bound))
        return res
