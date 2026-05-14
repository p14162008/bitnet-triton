"""
PTQ-to-ternary with LoRA + distillation recovery.

Naive PTQ destroys any HF model (see `ternarize_any.py`). This script
tests whether a small bf16 LoRA adapter, trained briefly with logit
distillation from the original bf16 model, can recover usable quality.

If it works, this is the interesting thing: you keep 99% of the weight
memory as ternary (stored 2-bit-packed in production) and pay only a
small bf16 LoRA tax on top. Total footprint stays close to the pure
ternary model, but quality approaches the bf16 original.

No external PEFT dependency -- LoRA is implemented inline.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from quality_eval import WIKITEXT_SAMPLE
from ternarize_any import ternarize_model_, perplexity


# ---------------------------------------------------------------------------
# Inline LoRA wrapper (no `peft` required)
# ---------------------------------------------------------------------------

class TernaryLinearWithLoRA(nn.Module):
    """Wraps a frozen ternary `nn.Linear` with a trainable rank-r LoRA path.
    Output: F.linear(x, W_tern, bias) + alpha/r * (x @ A^T @ B^T)."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: int = 64):
        super().__init__()
        self.out_features = base.out_features
        self.in_features = base.in_features
        self.scaling = alpha / r
        self.r = r

        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        device = self.weight.device
        dtype = self.weight.dtype
        self.lora_A = nn.Parameter(torch.zeros(r, self.in_features, dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B stays zero: forward output at init == pure ternary output.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        # LoRA path: x @ A^T @ B^T  (broadcasts over batch/seq dims)
        lora_out = x @ self.lora_A.T
        lora_out = lora_out @ self.lora_B.T
        return base + self.scaling * lora_out


def attach_lora_to_linears(model: nn.Module, r: int, alpha: int,
                           skip: set[str] | None = None) -> int:
    """Replace every nn.Linear (except those in `skip`) with a
    TernaryLinearWithLoRA wrapping the same weight. Returns # replaced."""
    if skip is None:
        skip = {"lm_head"}
    n = 0
    for name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            qual = f"{name}.{child_name}" if name else child_name
            if any(s in qual for s in skip):
                continue
            wrapped = TernaryLinearWithLoRA(child, r=r, alpha=alpha)
            setattr(parent, child_name, wrapped)
            n += 1
    return n


def count_lora_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training-data loader
# ---------------------------------------------------------------------------

def make_batches(tokenizer, text: str, seq_len: int, device: str) -> torch.Tensor:
    """Tokenize `text`, split into non-overlapping `seq_len` chunks.
    Returns (N, seq_len) int64 tensor on `device`."""
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n_chunks = ids.shape[0] // seq_len
    if n_chunks == 0:
        raise RuntimeError(f"Calibration text too short ({ids.shape[0]} < {seq_len})")
    return ids[: n_chunks * seq_len].view(n_chunks, seq_len).to(device)


# ---------------------------------------------------------------------------
# Distillation loss
# ---------------------------------------------------------------------------

def distill_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                    temperature: float = 2.0) -> torch.Tensor:
    """KL(student || teacher) with temperature, averaged over tokens.
    `logits` shape: (B, T, V)."""
    s = student_logits.float() / temperature
    t = teacher_logits.float() / temperature
    log_p_s = F.log_softmax(s, dim=-1)
    p_t = F.softmax(t, dim=-1)
    # KL(P_t || P_s) = sum P_t (log P_t - log P_s); HuggingFace distill loss is
    # typically KL(softmax(teacher) || softmax(student)) × T^2
    kl = (p_t * (p_t.clamp(min=1e-12).log() - log_p_s)).sum(dim=-1)
    return kl.mean() * (temperature ** 2)


# ---------------------------------------------------------------------------
# Calibration text (repeat the wikitext sample a few times so we get enough
# tokens for distillation to move the adapter weights).
# ---------------------------------------------------------------------------

# Held-out eval text (different domain: physics + CS mix) so the PPL number
# measures generalisation, not memorisation of the calibration set.
EVAL_TEXT = (
    "In computer science , a hash table is a data structure that implements an "
    "associative array , a structure that can map keys to values . A hash table uses "
    "a hash function to compute an index , also called a hash code , into an array of "
    "buckets or slots , from which the desired value can be found . During lookup , "
    "the key is hashed and the resulting hash indicates where the corresponding value "
    "is stored . Most hash table designs employ an imperfect hash function . Hash "
    "collisions , where the hash function generates the same index for more than one "
    "key , typically must be accommodated in some way . \n"
    "In a well @-@ dimensioned hash table , the average time complexity for each "
    "lookup is independent of the number of elements stored in the table . Many hash "
    "table designs also allow arbitrary insertions and deletions of key @-@ value "
    "pairs at amortized constant average cost per operation . Hashing is an example "
    "of a space @-@ time tradeoff . If memory is infinite , the entire key can be "
    "used directly as an index to locate its value with a single memory access . On "
    "the other hand , if infinite time is available , values can be stored without "
    "regard for their keys , and a binary search or linear search can be used to "
    "retrieve the element . \n"
    "The laws of thermodynamics are a set of scientific laws which define a group of "
    "physical quantities , such as temperature , energy , and entropy , that "
    "characterize thermodynamic systems in thermodynamic equilibrium . The laws also "
    "use various parameters for thermodynamic processes , such as thermodynamic work "
    "and heat , and establish relationships between them . They state empirical facts "
    "that form a basis of precluding the possibility of certain phenomena , such as "
    "perpetual motion . In addition to their use in thermodynamics , they are "
    "important fundamental laws of physics in general and are applicable in other "
    "natural sciences . \n"
)

# More diverse calibration text to avoid overfitting the LoRA to a single
# topic. Still small enough to download-free; in production you'd use
# wikitext-103 or C4.
EXTRA_CALIB = (
    "The Industrial Revolution , sometimes divided into the First Industrial Revolution "
    "and Second Industrial Revolution , was a period of global transition of human "
    "economy towards more efficient and stable manufacturing processes that succeeded "
    "the Agricultural Revolution . Beginning in Great Britain around 1760 , the "
    "Industrial Revolution spread to continental Europe and the United States . This "
    "transition included going from hand production methods to machines , new chemical "
    "manufacturing and iron production processes , the increasing use of water power "
    "and steam power , the development of machine tools and the rise of the mechanized "
    "factory system . \n"
    "Photosynthesis is a biological process used by many cellular organisms to convert "
    "light energy into chemical energy , which is stored in organic compounds that can "
    "later be metabolized through cellular respiration to fuel the organism 's "
    "activities . The term usually refers to oxygenic photosynthesis , where oxygen "
    "is produced as a by @-@ product , and some of the chemical energy produced is "
    "stored in carbohydrate molecules such as sugars , starch , glycogen and cellulose "
    ", which are synthesized from endergonic reactions of carbon dioxide with water . \n"
    "In music , a melody is a linear succession of musical tones that the listener "
    "perceives as a single entity . In its most literal sense , a melody is a "
    "combination of pitch and rhythm , while more figuratively , the term can include "
    "other musical elements such as tonal colour . It is the foreground to the "
    "background accompaniment . A line or part need not be a foreground melody . \n"
    "The Great Pyramid of Giza is the largest Egyptian pyramid . It served as the "
    "tomb of pharaoh Khufu , who ruled during the Fourth Dynasty of the Old Kingdom . "
    "Built c . 2600 BCE over a period of about 27 years , the pyramid is the oldest of "
    "the Seven Wonders of the Ancient World , and the only wonder that has remained "
    "largely intact . As part of the Giza pyramid complex , it borders present @-@ "
    "day Giza in Greater Cairo , Egypt . \n"
)

CALIB_TEXT_FALLBACK = ((WIKITEXT_SAMPLE + "\n" + EXTRA_CALIB + "\n") * 3)


def load_calib_text(n_chars: int = 2_000_000) -> str:
    """Pull `n_chars` of wikitext-2 train split; fall back to the embedded
    snippet if the `datasets` library isn't available or offline."""
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        out = []
        total = 0
        for row in ds:
            t = row["text"]
            if not t.strip():
                continue
            out.append(t)
            total += len(t)
            if total >= n_chars:
                break
        return "\n".join(out)
    except Exception as e:
        print(f"[rec] datasets unavailable ({e!s}), falling back to embedded snippet")
        return CALIB_TEXT_FALLBACK


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--calib_chars", type=int, default=1_500_000)
    args = parser.parse_args()

    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    torch.compile = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    print(f"[rec] loading teacher ({args.model}) bf16 on {device}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    teacher = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    print(f"[rec] loading student (same model), then ternarising in-place...")
    student = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=device)
    for p in student.parameters():
        p.requires_grad_(False)
    stats = ternarize_model_(student)
    print(f"       ternarised {stats['n_linears_ternarized']} linears "
          f"({stats['n_params_ternarized']/1e6:.1f}M params)")

    print(f"[rec] measuring BASELINES on held-out eval text...")
    ppl_bf, n_tok = perplexity(teacher, tok, EVAL_TEXT)
    print(f"       teacher (bf16) PPL   = {ppl_bf:.4f}   ({n_tok} tokens)")
    ppl_tern_no_lora, _ = perplexity(student, tok, EVAL_TEXT)
    print(f"       student (ternary, no LoRA) PPL = {ppl_tern_no_lora:.4f}")

    print(f"[rec] attaching LoRA (r={args.lora_r}, alpha={args.lora_alpha})...")
    n_wrapped = attach_lora_to_linears(student, r=args.lora_r, alpha=args.lora_alpha)
    n_train = count_lora_params(student)
    print(f"       wrapped {n_wrapped} linears, {n_train/1e6:.2f}M trainable params "
          f"({n_train/stats['n_params_ternarized']*100:.2f}% of ternarised weights)")

    print(f"[rec] building calibration set from wikitext-2 train...")
    calib_text = load_calib_text(n_chars=args.calib_chars)
    print(f"       got {len(calib_text):,} chars of calibration text")
    batches = make_batches(tok, calib_text, args.seq_len, device)
    print(f"       {batches.shape[0]} chunks of {args.seq_len} tokens")

    trainable = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)

    print(f"[rec] distilling for {args.steps} steps (bs={args.batch_size}, lr={args.lr})...")
    student.train()
    t0 = time.time()
    n_chunks = batches.shape[0]
    log_every = max(10, args.steps // 20)
    for step in range(args.steps):
        idx = torch.randint(0, n_chunks, (args.batch_size,))
        ids = batches[idx]
        with torch.no_grad():
            tlog = teacher(input_ids=ids).logits
        slog = student(input_ids=ids).logits
        loss = distill_kl_loss(slog, tlog, temperature=args.temperature)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if (step + 1) % log_every == 0 or step == 0:
            print(f"   step {step+1:4d}/{args.steps}  loss={loss.item():.4f}")
    dt = time.time() - t0
    print(f"[rec] distillation done in {dt:.1f}s ({dt/args.steps*1000:.1f} ms/step)")

    student.eval()
    print(f"[rec] measuring RECOVERED student PPL on held-out eval text...")
    ppl_rec, _ = perplexity(student, tok, EVAL_TEXT)
    print()

    print("=" * 66)
    print(f"Model                : {args.model}")
    print(f"Baseline bf16 PPL    : {ppl_bf:.4f}")
    print(f"Ternary (no LoRA)    : {ppl_tern_no_lora:.4f}   "
          f"({(ppl_tern_no_lora/ppl_bf - 1)*100:+.1f}% vs bf16)")
    print(f"Ternary + LoRA recov : {ppl_rec:.4f}   "
          f"({(ppl_rec/ppl_bf - 1)*100:+.1f}% vs bf16)")
    print(f"LoRA params          : {n_train/1e6:.2f}M "
          f"({n_train/stats['n_params_ternarized']*100:.2f}% of ternarised weights)")
    print("=" * 66)


if __name__ == "__main__":
    main()
