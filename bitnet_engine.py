"""
BitNet inference engine built on top of HuggingFace's BitNet b1.58 model,
with HF's BitLinear forward replaced by our Triton int8-x-ternary kernel.

Public API
----------
    load_model(model_id, device="cuda", mode="triton" | "reference")
        -> (model, tokenizer)

    The returned model is a regular HF `BitNetForCausalLM` and works with
    `model.generate(...)` unchanged.

Design choices
--------------
* We DO NOT rewrite the transformer. We reuse HF's reference attention,
  RMSNorm, RoPE, MLP, KV cache, generation utilities, etc. Our only
  contribution at inference time is a faster BitLinear.
* Weights on disk are 2-bit packed uint8; we fix up HF's buggy loader
  (it forgets to widen the dtype so values underflow: {-1,0,1} -> {255,0,1}).
  We reinterpret the bytes as signed int8 and keep them as int8 in VRAM
  (1 byte per weight, 8x smaller than bf16, and directly consumable by the
  tensor-core int8 GEMM path).
"""
from __future__ import annotations

import os
# Must happen before `transformers` imports anything that calls @torch.compile,
# because triton-windows 3.6 is not ABI-compatible with torch 2.5's Inductor.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.compile = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.bitnet import AutoBitLinear, unpack_weights

from bitnet_kernel import bit_linear_forward_packed, pack_ternary_weights


# ---------------------------------------------------------------------------
# Weight canonicalization
# ---------------------------------------------------------------------------

def _canonicalize_bitlinear_weights(model: nn.Module) -> int:
    """
    Walk the model; for every AutoBitLinear, ensure the weight is stored as
    int8 ternary values (shape (out, in), values in {-1, 0, 1}).

    This has to handle three possible on-load states:
      (a) weight is packed 2-bit uint8 with shape (out/4, in)
          -> unpack to ternary bf16, cast to int8
      (b) weight is unpacked uint8 with shape (out, in) where HF underflowed
          ({-1,0,1} appear as bytes {255,0,1})
          -> reinterpret as signed int8
      (c) weight is already bf16 ternary (a well-behaved HF release)
          -> cast to int8

    Also moves weight_scale into a `.weight_scale_t` attribute as a (1,)
    bf16 tensor, so the forward pass never has to guess its type.
    """
    n_fixed = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, AutoBitLinear):
            continue
        w = mod.weight.data
        if w.dtype == torch.uint8:
            if w.shape == (mod.out_features // 4, mod.in_features):
                unpacked = unpack_weights(w, dtype=torch.int8)     # {-1,0,1}
                w_int8 = unpacked.to(torch.int8)
            elif w.shape == (mod.out_features, mod.in_features):
                w_int8 = w.view(torch.int8)                        # {-1,0,1}
            else:
                raise RuntimeError(
                    f"{name}: unexpected packed shape {tuple(w.shape)} "
                    f"for ({mod.out_features}, {mod.in_features})"
                )
        elif w.dtype in (torch.bfloat16, torch.float16, torch.float32):
            w_int8 = w.round().clamp(-1, 1).to(torch.int8)
        elif w.dtype == torch.int8:
            w_int8 = w
        else:
            raise RuntimeError(f"{name}: unsupported weight dtype {w.dtype}")

        assert w_int8.shape == (mod.out_features, mod.in_features)
        w_int8 = w_int8.clamp_(-1, 1).contiguous()

        # Pack the int8 ternary weights into 2-bit-per-value uint8 storage,
        # (out, in/4). This is 4x smaller in VRAM than the int8 layout and
        # 8x smaller than HF's default bf16 materialisation.
        assert mod.in_features % 4 == 0, (
            f"{name}: in_features={mod.in_features} must be divisible by 4"
        )
        w_packed = pack_ternary_weights(w_int8)

        del mod._parameters["weight"]
        mod.register_buffer("weight", w_packed, persistent=False)
        mod.in_features_unpacked = mod.in_features
        mod.weight_scale_t = (
            mod.weight_scale.detach().to(torch.float32).view(1).contiguous()
        )
        n_fixed += 1
    return n_fixed


# ---------------------------------------------------------------------------
# Forward replacement
# ---------------------------------------------------------------------------

def _triton_forward(self: AutoBitLinear, x: torch.Tensor) -> torch.Tensor:
    if self.rms_norm is not None:
        x = self.rms_norm(x)
    return bit_linear_forward_packed(
        x,
        self.weight,                  # uint8 packed, (N, K/4)
        self.in_features_unpacked,    # K
        self.weight_scale_t,          # (1,) fp32
        bias=self.bias,
    )


def _reference_forward(self: AutoBitLinear, x: torch.Tensor) -> torch.Tensor:
    """HF-style reference forward for comparison. Unpacks the stored 2-bit
    buffer into a cached bf16 weight on first call so the per-forward cost is
    the same F.linear call HF would execute. Used only by correctness_test /
    benchmark; production uses `_triton_forward`."""
    from bitnet_kernel import unpack_ternary_weights
    if self.rms_norm is not None:
        x = self.rms_norm(x)

    orig_dtype = x.dtype
    x_f = x.to(torch.float32)
    scale = 127.0 / x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_q = (x_f * scale).round_().clamp_(-128, 127) / scale
    x_deq = x_q.to(orig_dtype)

    cached = getattr(self, "_ref_weight_bf", None)
    if cached is None or cached.dtype != orig_dtype:
        w_int8 = unpack_ternary_weights(self.weight, self.in_features_unpacked)
        cached = w_int8.to(orig_dtype).contiguous()
        self._ref_weight_bf = cached
    y = F.linear(x_deq, cached)
    y = y * self.weight_scale_t.to(orig_dtype)
    if self.bias is not None:
        y = y + self.bias
    return y


def _install_forward(model: nn.Module, mode: str) -> int:
    if mode == "triton":
        new_fwd = _triton_forward
    elif mode == "reference":
        new_fwd = _reference_forward
    else:
        raise ValueError(f"mode must be 'triton' or 'reference', got {mode!r}")

    n = 0
    for mod in model.modules():
        if isinstance(mod, AutoBitLinear):
            mod.forward = new_fwd.__get__(mod, AutoBitLinear)
            n += 1
    return n


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

def _warmup(model: nn.Module, tok, verbose: bool) -> None:
    """Pre-run prefill + decode once so Triton autotunes and caches kernels
    for the common shapes (M=1 decode, and prefill at a handful of prompt
    lengths). Without this the first user request pays ~20-40 s of
    autotuning per layer."""
    device = model.device
    if verbose:
        print("[engine] warming up Triton kernels", end="", flush=True)

    prompts = [
        "Hello.",
        "The ternary weight format is efficient because",
        ("Low-bit quantization reduces memory bandwidth and cache pressure, "
         "allowing larger models to fit on cheaper hardware. "),
    ]
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device).input_ids
        with torch.inference_mode():
            out = model.generate(input_ids=ids, max_new_tokens=4,
                                 do_sample=False, use_cache=True,
                                 pad_token_id=tok.eos_token_id)
        if verbose:
            print(".", end="", flush=True)
    torch.cuda.synchronize()
    if verbose:
        print(" done")


def load_model(
    model_id: str = "models/BitNet-b1.58-2B-4T",
    device: str = "cuda:0",
    mode: str = "triton",
    warmup: bool = True,
    verbose: bool = True,
) -> tuple[nn.Module, "AutoTokenizer"]:
    """Load BitNet and rewire its BitLinear layers for the chosen backend."""
    if verbose:
        print(f"[engine] loading {model_id!r} on {device} (mode={mode})")

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()
    n_fixed = _canonicalize_bitlinear_weights(model)
    n_wired = _install_forward(model, mode)

    if verbose:
        vram_gb = torch.cuda.memory_allocated(device) / 1024**3
        print(f"[engine] canonicalized={n_fixed} wired={n_wired} VRAM={vram_gb:.2f} GB")

    if warmup and mode == "triton":
        _warmup(model, tok, verbose=verbose)

    return model, tok


if __name__ == "__main__":
    import time
    model, tok = load_model(mode="triton")

    prompt = "The future of 1.58-bit computing is"
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    # Warmup (first run triggers Triton autotuning).
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False,
                           pad_token_id=tok.eos_token_id)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new = out.shape[1] - inputs.input_ids.shape[1]

    print(f"\n--- OUTPUT ---\n{tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)}\n--------------")
    print(f"{new} tokens in {dt:.2f}s = {new/dt:.2f} tok/s (triton)")
