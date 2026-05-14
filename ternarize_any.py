"""
Post-training ternary quantization for any HuggingFace causal LM.

This is an experiment: take a model that was trained in bf16 and see
whether we can turn its linear-layer weights into ternary {-1, 0, +1}
with per-output-row scales, without any further training.

Background: the BitNet b1.58 paper reports that ternary quantization
"only works if you train from scratch". The experimental question is
exactly how bad naive PTQ is. We measure wikitext-2 PPL before and
after ternarization on a small off-the-shelf model (Qwen2.5-0.5B by
default) and report the degradation honestly.

Ternarization rule (per output row, matches BitNet paper):
    scale_i = mean(|w_i|)
    w_tern_i = clamp(round(w_i / scale_i), -1, 1)

We skip:
  - embedding tables (lm_head, embed_tokens) -- those are not linears
  - LayerNorm / RMSNorm -- those are not linears
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn as nn

# Re-use the wikitext sample from quality_eval so results are comparable
from quality_eval import WIKITEXT_SAMPLE


def ternarize_weight_absmean(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-row absmean ternarization (BitNet b1.58 formula).

    Args:
        w: (out, in) fp16/bf16/fp32 weight tensor.

    Returns:
        (w_tern_bf16, scale_bf16) where `w_tern_bf16` has the same shape as
        `w` with values in {-scale_i, 0, +scale_i}, and `scale_bf16` has
        shape (out, 1). Storing the scaled bf16 tensor (instead of int8 +
        separate scale) keeps this function drop-in compatible with any HF
        model's existing nn.Linear.
    """
    w_f = w.to(torch.float32)
    scale = w_f.abs().mean(dim=-1, keepdim=True).clamp_(min=1e-5)  # (out, 1)
    w_int = torch.round(w_f / scale).clamp_(-1.0, 1.0)
    return (w_int * scale).to(w.dtype), scale.to(w.dtype)


@torch.no_grad()
def ternarize_model_(model: nn.Module, skip: set[str] | None = None) -> dict:
    """In-place ternarize every `nn.Linear` in the model except `lm_head`
    and anything whose qualified name contains a string in `skip`.

    Returns a dict of stats.
    """
    if skip is None:
        skip = {"lm_head"}
    n_linears = 0
    n_skipped = 0
    n_params_ternary = 0
    n_params_total = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in skip):
            n_skipped += 1
            n_params_total += mod.weight.numel()
            continue
        new_w, _scale = ternarize_weight_absmean(mod.weight.data)
        mod.weight.data.copy_(new_w)
        n_linears += 1
        n_params_ternary += mod.weight.numel()
        n_params_total += mod.weight.numel()
    return {
        "n_linears_ternarized": n_linears,
        "n_linears_skipped": n_skipped,
        "pct_params_ternarized": n_params_ternary / max(n_params_total, 1) * 100.0,
        "n_params_ternarized": n_params_ternary,
    }


def perplexity(model, tokenizer, text: str, stride: int = 512, max_length: int = 1024) -> tuple[float, int]:
    enc = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    seq_len = enc.shape[1]
    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        ids = enc[:, begin:end]
        tgt = ids.clone()
        tgt[:, :-trg_len] = -100
        with torch.no_grad():
            out = model(input_ids=ids, labels=tgt)
        n_unmasked = (tgt != -100).sum().item() - 1
        nll_sum += out.loss.float().item() * n_unmasked
        n_tokens += n_unmasked
        prev_end = end
        if end == seq_len:
            break
    return math.exp(nll_sum / max(n_tokens, 1)), n_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--text", default="")
    args = parser.parse_args()

    import os
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    torch.compile = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    print(f"[ptq] loading {args.model} in {dtype}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map=device
    )
    model.eval()

    text = args.text or WIKITEXT_SAMPLE

    print("[ptq] baseline (bf16) PPL...")
    t0 = time.time()
    ppl_bf, n_tok = perplexity(model, tok, text)
    dt_bf = time.time() - t0
    print(f"  bf16 PPL = {ppl_bf:.4f}   ({n_tok} tokens, {dt_bf:.1f}s)")

    print("[ptq] ternarizing all linear layers (except lm_head)...")
    stats = ternarize_model_(model)
    print(f"  ternarized {stats['n_linears_ternarized']} linears, "
          f"skipped {stats['n_linears_skipped']}, "
          f"~{stats['n_params_ternarized']/1e6:.1f}M params "
          f"({stats['pct_params_ternarized']:.1f}% of total)")

    print("[ptq] ternary PPL...")
    t0 = time.time()
    ppl_tern, _ = perplexity(model, tok, text)
    dt_tern = time.time() - t0
    print(f"  ternary PPL = {ppl_tern:.4f}   ({n_tok} tokens, {dt_tern:.1f}s)")

    delta = ppl_tern - ppl_bf
    rel = delta / ppl_bf * 100.0
    print()
    print("------------------------------------------------------")
    print(f"Model           : {args.model}")
    print(f"Baseline PPL    : {ppl_bf:.4f}")
    print(f"Ternary PPL     : {ppl_tern:.4f}")
    print(f"Absolute delta  : {delta:+.4f}")
    print(f"Relative delta  : {rel:+.2f}%")
    if rel > 100.0:
        verdict = "SEVERE - model is essentially broken, LoRA recovery required"
    elif rel > 25.0:
        verdict = "POOR - would need distillation or LoRA to be usable"
    elif rel > 5.0:
        verdict = "FAIR - approaching a usable operating point"
    else:
        verdict = "STRONG - PTQ alone is viable at this ratio"
    print(f"Verdict         : {verdict}")
    print("------------------------------------------------------")


if __name__ == "__main__":
    main()
