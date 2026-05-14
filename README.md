# bitnet-triton

A custom Triton kernel for **1.58-bit (ternary weight)** LLM inference, plus a research experiment in post-training ternarisation. Designed to make `microsoft/bitnet-b1.58-2B-4T` run fast and memory-efficient on a consumer laptop GPU.

## Headline numbers

`microsoft/bitnet-b1.58-2B-4T` · RTX 4060 Laptop (8 GB) · 250-token prompt · greedy decode · batch 1 · bf16.

| | HF reference | **This repo** | |
|---|---:|---:|---:|
| Peak VRAM (model + KV cache) | 5.03 GB | **1.14 GB** | **4.41× less** |
| Prefill latency (median) | 267.2 ms | **193.6 ms** | **1.38× faster** |
| Decode throughput | 8.09 tok/s | **12.39 tok/s** | **1.53× faster** |
| Wikitext-2 perplexity | 9.594 | 9.620 | +0.26 % (within bf16 noise) |
| Top-1 token agreement | — | 83 – 100 % | across 5 prompts |

Every number above is reproducible with the scripts in this repo. See [Reproduce](#reproduce).

## 30-second demo

```bash
git clone https://github.com/p14162008/bitnet-triton.git && cd bitnet-triton
python -m venv venv && . venv/bin/activate          # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Download weights (~1.2 GB)
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('microsoft/bitnet-b1.58-2B-4T', local_dir='models/BitNet-b1.58-2B-4T')"

python demo.py --prompt "Explain 1.58-bit inference in three sentences."
```

Output:

```
=== BitNet 1.58-bit demo ===
Device: NVIDIA GeForce RTX 4060 Laptop GPU
Mode:   triton
> Explain 1.58-bit inference in three sentences.
  In 1.58-bit inference, each weight is represented using one of three values...
  [prompt 13t | generated 120t in 9.84s | TTFT 215 ms | 12.43 tok/s decode |
   peak VRAM 1.14 GB]
```

## How the kernel works

HuggingFace's `AutoBitLinear.forward` dequantises the packed weight back to bf16 every call, then runs a bf16 `F.linear`:

```text
x_int8 = activation_quant(x_bf16)                   # per-row int8 (cascade of ~5 torch launches)
w_bf16 = unpack(stored_packed_weight).cast(bf16)    # full (N, K) bf16 tensor materialised in VRAM
y_bf16 = F.linear(x_int8.cast(bf16), w_bf16)        # bf16 tensor-core GEMM
y      = y_bf16 * weight_scale
```

This repo replaces that with a fused Triton pipeline:

```text
x_int8, inv_scale_fp32 = activation_quant_int8_triton(x_bf16)         # ONE fused launch
w_packed (uint8, (N, K/4))                                            # stays packed in VRAM
acc_int32 = int8_gemm_tensorcore(x_int8, unpack_inline(w_packed))     # int8 MMA, weights unpacked inside the kernel
y_bf16 = (acc_int32.cast(fp32) * inv_scale * weight_scale).cast(bf16)
```

Three wins, each measurable:

- **4× less weight memory.** Weights are stored as `(N, K/4)` `uint8` (four ternary values per byte) and unpacked inline inside the GEMM. The `(N, K)` int8 tensor is never materialised.
- **Native INT8 tensor-core matmul.** Ada/Ampere int8 MMA has ~2× the effective throughput of bf16; most visible on prefill.
- **One fused launch for activation quantisation.** Eliminates ~5 PyTorch kernel launches per linear layer. With 30 layers this is ~60 % of the decode-throughput win at batch 1.

## File layout

| File | Purpose |
|---|---|
| `bitnet_kernel.py` | 2-bit packed Triton GEMM/GEMV kernels + fused per-row activation quant. Autotuned. |
| `bitnet_engine.py` | Model loader, weight canonicaliser + packer, `BitLinear` swap, warmup. |
| `demo.py` | Streaming CLI with TTFT, tok/s, VRAM print-out. |
| `benchmark.py` | Head-to-head reference vs Triton for prefill, decode, VRAM. |
| `correctness_test.py` | Logits-level top-1 / KL comparison vs the reference path. |
| `quality_eval.py` | Wikitext-2 perplexity comparison. |
| `ternarize_any.py` | Research: absmean PTQ-to-ternary on any HF causal LM. |
| `ternarize_recover.py` | Research: LoRA + logit distillation to recover quality post-PTQ. |

## Reproduce

```bash
python correctness_test.py           # top-1 / KL vs reference (should be ~identical)
python quality_eval.py               # wikitext-2 PPL, both paths
python benchmark.py                  # prefill / decode / VRAM, both paths
python demo.py --mode reference      # same demo against HF math
```

## Research extension — post-training ternarisation

The BitNet paper claims 1.58-bit only works if the model is trained from scratch at that precision. This section tests whether a small bf16 LoRA adapter, trained briefly with logit distillation from the original bf16 model, can close that gap for an *existing* checkpoint.

Setup on `Qwen/Qwen2.5-0.5B`:

- Per-output-row absmean ternarisation on every `nn.Linear` except `lm_head`.
- Rank-32 LoRA on all 168 ternarised linears — 17.6 M parameters, ≈ 5 % of ternarised weight count.
- KL distillation against the bf16 teacher, temperature 2, 1.5 MB wikitext-2 calibration, 800 AdamW steps at 5e-4, batch 4 × seq 256.
- Evaluation on held-out wikitext (not in calibration set).

| Stage | Held-out PPL | vs bf16 teacher |
|---|---:|---:|
| bf16 teacher (`Qwen2.5-0.5B`) | **9.87** | 1.0× |
| Naive ternary, no recovery | 662 241 | ~67 000× worse (model is broken) |
| Ternary + rank-32 LoRA, 800 distill steps | **83** | 8.4× worse |

Reading these honestly: naive PTQ to ternary destroys the model (confirms the paper). 15 minutes of LoRA distillation on 1.5 MB of text brings PPL back by ~8000×, but the result (PPL 83) is still 8.4× worse than the bf16 baseline. **This is directional evidence, not a usable model.** With a real training budget (wikitext-103 / C4, 10 000 steps, feature-level distillation in addition to logit KL) the gap should close further.

```bash
python ternarize_any.py --model Qwen/Qwen2.5-0.5B
python ternarize_recover.py --lora_r 32 --steps 800 --batch_size 4 --lr 5e-4
```

## Honest limitations

- **The 1.58-bit idea is Microsoft's** ([BitNet b1.58 paper](https://arxiv.org/abs/2402.17764)). The contribution here is the production inference plumbing — 2-bit-packed Triton int8×ternary kernel, fused activation quant, weight canonicaliser, and the PTQ recovery experiment. Cite the original paper before claiming the underlying method.
- **All Part 1 numbers are single-stream bf16 greedy decode, batch 1.** They will change with batch size, prompt length, sampling, and GPU. Benchmark on your target hardware before quoting.
- **PTQ recovery to PPL 83 is not a usable model.** It is a proof that the gradient signal flows correctly and that LoRA capacity is in the right ballpark, nothing more.
- **Comparable work exists.** Microsoft BitBLAS, Marlin (4-bit GPU), `bitnet.cpp` (CPU TL1/TL2), and on the PTQ side: OneBit, BitDistiller, PB-LLM. Benchmark and cite against those, not against a naïve FP16 baseline, before making external claims.

## Next work items

1. Train the recovery adapter on wikitext-103 + C4 instead of 1.5 MB of wikitext-2.
2. Feature-level distillation (match hidden states) in addition to logit KL.
3. Mixed-precision adapters — keep `lm_head` / `down_proj` higher-precision.
4. Run Part 1 benchmarks on H100 / L40S with continuous batching before any external performance claim.
5. Package the kernel as `pip install bitnet-triton` that wraps any HF `AutoBitLinear` model transparently.

## Environment

Developed on Windows 11 + RTX 4060 Laptop (Ada, 8 GB) + CUDA 12.1 + Triton 3.6 (Windows build). The kernels should run on any Ampere (sm_80+) or newer GPU without changes — the autotuner picks its own block shapes per device.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

- Microsoft Research for the [BitNet b1.58 paper](https://arxiv.org/abs/2402.17764) and the released `microsoft/bitnet-b1.58-2B-4T` checkpoint.
- The OpenAI Triton team and the Triton-Windows port.
