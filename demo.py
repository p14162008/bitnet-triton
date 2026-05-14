"""
Streaming demo for BitNet b1.58 2B running on the Triton int8-x-ternary kernel.

Usage:
    python demo.py
    python demo.py --prompt "Write a haiku about transistors."
    python demo.py --mode reference                 # use reference math instead
    python demo.py --max-new-tokens 256 --interactive
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch
from transformers import TextIteratorStreamer

from bitnet_engine import load_model


def run_once(model, tok, prompt: str, max_new_tokens: int):
    import threading
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs.input_ids.shape[1]
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.eos_token_id,
        streamer=streamer,
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_first = None

    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    print(f"\n> {prompt}")
    print("  ", end="", flush=True)
    full_text = ""
    for chunk in streamer:
        if t_first is None:
            t_first = time.perf_counter()
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full_text += chunk
    thread.join()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ttft = (t_first - t0) if t_first is not None else dt

    n_new = len(tok(full_text, add_special_tokens=False).input_ids)
    decode_dt = dt - ttft
    decode_tokps = (n_new - 1) / decode_dt if decode_dt > 0 and n_new > 1 else n_new / dt
    print(f"\n\n  [prompt {prompt_len}t | generated {n_new}t in {dt:.2f}s | "
          f"TTFT {ttft*1000:.0f} ms | {decode_tokps:.2f} tok/s decode | "
          f"peak VRAM {torch.cuda.max_memory_allocated()/1024**3:.2f} GB]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt",  default="Explain the appeal of 1.58-bit neural networks in three sentences.")
    ap.add_argument("--model",   default="models/BitNet-b1.58-2B-4T")
    ap.add_argument("--mode",    default="triton", choices=["triton", "reference"])
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    print(f"=== BitNet 1.58-bit demo ===")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Mode:   {args.mode}")

    model, tok = load_model(args.model, mode=args.mode, verbose=True)

    if args.interactive:
        print("\nInteractive mode. Type a prompt; empty line to quit.\n")
        while True:
            try:
                p = input("prompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not p:
                break
            run_once(model, tok, p, args.max_new_tokens)
    else:
        run_once(model, tok, args.prompt, args.max_new_tokens)


if __name__ == "__main__":
    main()
