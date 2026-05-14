"""
Honest end-to-end benchmark: our Triton int8 kernel vs a faithful reference
forward, same model, same weights, same prompts, same seeds.

Reports:
  * prefill latency     (time to first token on a long prompt)
  * decode throughput   (tokens/sec for M=1 generation)
  * peak VRAM           (weights + activations + KV cache)
  * output hash         (so it is obvious when numbers come from different runs)

Notes on fairness
-----------------
The "reference" path here is NOT stock HF (stock HF is broken on this Windows
setup because torch.compile + triton-windows don't agree). Instead it is
`_reference_forward` in `bitnet_engine.py`, which implements exactly the same
math as HF's `AutoBitLinear.forward` (activation-quant-dequant + bf16 linear +
weight_scale multiply), using the same canonicalised int8 weights.  That's
still the right baseline: it is how BitNet is supposed to run on GPU right now
upstream.
"""
from __future__ import annotations

import gc
import hashlib
import os
import statistics
import time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch
from bitnet_engine import load_model, _install_forward


PROMPTS = [
    "The future of 1.58-bit computing is",
    "Explain the difference between a CPU and a GPU in simple terms.",
    "A short story about a robot who learns to paint:",
    "List five reasons low-bit neural networks matter:",
    "Translate the following sentence into French: 'The cat is on the mat.'",
]

LONG_PROMPT = (
    "The following is a detailed technical essay about the engineering "
    "trade-offs involved in running large language models on consumer "
    "hardware. It covers memory bandwidth, cache hierarchies, the role of "
    "tensor cores in modern GPUs, and the opportunities created by "
    "low-bit quantisation methods such as 1.58-bit ternary weights. "
) * 4                          # ~ 200 prompt tokens after tokenisation
MAX_NEW_TOKENS = 128
DECODE_REPEATS = 3


def _sync():
    torch.cuda.synchronize()


def _hash_tokens(t: torch.Tensor) -> str:
    return hashlib.sha1(t.cpu().numpy().tobytes()).hexdigest()[:12]


def bench_one_mode(mode: str) -> dict:
    torch.cuda.empty_cache()
    gc.collect()

    model, tok = load_model(mode=mode, verbose=True)

    # -------- warmup (triggers autotune and caches kernels) --------
    warm_inputs = tok(PROMPTS[0], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        _ = model.generate(**warm_inputs, max_new_tokens=8,
                           do_sample=False, pad_token_id=tok.eos_token_id,
                           use_cache=True)
        _ = model.generate(**warm_inputs, max_new_tokens=1,
                           do_sample=False, pad_token_id=tok.eos_token_id,
                           use_cache=True)
    _sync()

    # -------- prefill latency (time-to-first-token on a long prompt) --------
    long_inputs = tok(LONG_PROMPT, return_tensors="pt").to(model.device)
    prompt_len = long_inputs.input_ids.shape[1]
    prefill_times = []
    for _ in range(3):
        _sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model.generate(**long_inputs, max_new_tokens=1,
                               do_sample=False, pad_token_id=tok.eos_token_id,
                               use_cache=True)
        _sync()
        prefill_times.append(time.perf_counter() - t0)

    # -------- decode throughput (long generation from a short prompt) --------
    short_inputs = tok(PROMPTS[0], return_tensors="pt").to(model.device)
    torch.cuda.reset_peak_memory_stats()
    decode_tokps = []
    last_out = None
    for _ in range(DECODE_REPEATS):
        _sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**short_inputs,
                                 max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False,
                                 pad_token_id=tok.eos_token_id,
                                 use_cache=True)
        _sync()
        dt = time.perf_counter() - t0
        n_new = out.shape[1] - short_inputs.input_ids.shape[1]
        decode_tokps.append(n_new / dt)
        last_out = out

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    weights_gb = torch.cuda.memory_allocated() / 1024**3 - \
                 (last_out.numel() * 2 / 1024**3)      # rough

    result = {
        "mode": mode,
        "prompt_tokens": prompt_len,
        "prefill_p50_ms": statistics.median(prefill_times) * 1000,
        "prefill_min_ms": min(prefill_times) * 1000,
        "decode_tokps_mean": statistics.mean(decode_tokps),
        "decode_tokps_max": max(decode_tokps),
        "peak_vram_gb": peak_gb,
        "alloc_vram_gb": weights_gb,
        "output_preview": tok.decode(
            last_out[0, short_inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )[:120],
        "output_hash": _hash_tokens(
            last_out[0, short_inputs.input_ids.shape[1]:]
        ),
    }

    del model, tok
    torch.cuda.empty_cache()
    gc.collect()
    return result


def main():
    print("\n" + "=" * 78)
    print(" BitNet b1.58 2B Inference Benchmark".center(78))
    print(f" GPU: {torch.cuda.get_device_name(0)}".center(78))
    print("=" * 78)

    ref = bench_one_mode("reference")
    print()
    tri = bench_one_mode("triton")

    rows = [
        ("Mode",                "{}",                "mode"),
        ("Prompt tokens",       "{}",                "prompt_tokens"),
        ("Prefill p50 (ms)",    "{:.1f}",            "prefill_p50_ms"),
        ("Prefill min (ms)",    "{:.1f}",            "prefill_min_ms"),
        ("Decode mean (tok/s)", "{:.2f}",            "decode_tokps_mean"),
        ("Decode max  (tok/s)", "{:.2f}",            "decode_tokps_max"),
        ("Peak VRAM   (GB)",    "{:.2f}",            "peak_vram_gb"),
        ("Output hash",         "{}",                "output_hash"),
    ]
    print("\n" + "-" * 78)
    print(f"{'Metric':<24}{'Reference (HF math)':<26}{'Ours (Triton int8)':<24}{'Ratio':<6}")
    print("-" * 78)
    for label, fmt, key in rows:
        rv = fmt.format(ref[key])
        tv = fmt.format(tri[key])
        ratio = ""
        if key in ("decode_tokps_mean", "decode_tokps_max"):
            ratio = f"{tri[key]/ref[key]:.2f}x"
        elif key in ("prefill_p50_ms", "prefill_min_ms"):
            ratio = f"{ref[key]/tri[key]:.2f}x"
        elif key in ("peak_vram_gb",):
            ratio = f"{ref[key]/tri[key]:.2f}x"
        print(f"{label:<24}{rv:<26}{tv:<24}{ratio:<6}")
    print("-" * 78)
    print(f"\nReference preview: {ref['output_preview']!r}")
    print(f"Ours preview     : {tri['output_preview']!r}")


if __name__ == "__main__":
    main()
