"""
Wikitext-2 perplexity comparison between the reference and Triton paths.

This is the standard "does the quantized kernel hurt model quality" test.
We compute perplexity on a fixed chunk of wikitext-2-raw using both
implementations and report the delta. Any delta above a few percent would
indicate kernel divergence from the reference math.
"""
from __future__ import annotations

import math
import time

import torch

from bitnet_engine import load_model


MODEL_ID = "microsoft/bitnet-b1.58-2B-4T"

# A self-contained chunk of wikitext-2 test split (~8k chars). We embed it
# directly so the evaluation does not depend on `datasets` being installed.
WIKITEXT_SAMPLE = (
    "Robert Boulter is an English film , television and theatre actor . He had a guest starring role "
    "on the television series The Bill in 2000 . This was followed by a starring role in the play Herons "
    "written by Simon Stephens , which was performed in 2001 at the Royal Court Theatre . He had a "
    "guest role in the television series Judge John Deed in 2002 . In 2004 Boulter landed a role as "
    "\" Craig \" in the episode \" Teddy 's Story \" of the television series The Long Firm ; he starred "
    "alongside actors Mark Strong and Derek Jacobi . He was cast in the 2005 theatre productions of the "
    "Philip Ridley play Mercury Fur , which was performed at the Drum Theatre in Plymouth and the "
    "Menier Chocolate Factory in London . He was directed by John Tiffany and starred alongside Ben "
    "Whishaw , Shane Zaza , Harry Kent , Fraser Ayres , Sophie Stanton and Dominic Hall . \n"
    "In 2006 , Boulter starred alongside Whishaw in the play Citizenship written by Mark Ravenhill . "
    "He appeared on a 2006 episode of the television series , Doctors , followed by a role in the 2007 "
    "theatre production of How to Curse directed by Josie Rourke . How to Curse was performed at "
    "Bush Theatre in the London Borough of Hammersmith and Fulham . Boulter starred in two films in "
    "2008 , Daylight Robbery by filmmaker Paris Leonti , and Donkey Punch directed by Olly Blackburn . "
    "In May 2008 , Boulter made a guest appearance on a two @-@ part episode arc of the television "
    "series Waking the Dead , followed by an appearance on the television series Survivors in November "
    "2008 . He had a recurring role in ten episodes of the television series Casualty in 2010 , as \" "
    "Kieron Fletcher \" . Boulter starred in the 2011 film Mercenaries directed by Paris Leonti . \n"
    "= = Career = = \n"
    "In 2000 Boulter had a guest @-@ starring role on the television series The Bill ; he portrayed \" "
    "Scott Parry \" in the episode , \" In Safe Hands \" . Boulter starred as \" Scott \" in the play "
    "Herons written by Simon Stephens , which was performed in 2001 at the Royal Court Theatre . "
    "A review of Boulter 's performance in The Independent on Sunday described him as \" horribly "
    "menacing \" in the role , and he received critical reviews from Benedict Nightingale from The Times , "
    "who said \" Boulter conveys the vulnerability beneath the menace with appalling precision \" . "
    "He had a guest role in the television series Judge John Deed in 2002 . In 2004 Boulter landed a "
    "role as \" Craig \" in the episode \" Teddy 's Story \" of the television series The Long Firm ; "
    "he starred alongside actors Mark Strong and Derek Jacobi . Boulter was directed by Hollywood "
    "director Danny Boyle for the BBC Two television series Scoring in 2000 . \n"
    "In 2005 Boulter was cast in the production of the Philip Ridley play Mercury Fur , which was "
    "performed at the Drum Theatre in Plymouth and the Menier Chocolate Factory in London . He was "
    "directed by John Tiffany and starred alongside actors Ben Whishaw , Shane Zaza , Harry Kent , "
    "Fraser Ayres , Sophie Stanton and Dominic Hall . Boulter received a favorable review in The Daily "
    "Telegraph : \" The acting is shatteringly intense , with wired performances from Ben Whishaw "
    "( now unrecognisable from his performance as Trevor Nunn 's Hamlet ) , Robert Boulter , Shane Zaza "
    "and Fraser Ayres \" . The Guardian noted , \" Ben Whishaw and Robert Boulter offer tenderness amid "
    "the savagery \" . In 2006 , Boulter starred alongside Whishaw in the play Citizenship written by "
    "Mark Ravenhill . The play was part of a series which featured different playwrights , titled "
    "Burn / Chatroom / Citizenship . In a 2006 interview , fellow actor Ben Whishaw identified Boulter "
    "as one of his favorite co @-@ stars : \" I loved working with a guy called Robert Boulter , who "
    "was in the triple bill of Burn , Chatroom and Citizenship at the National . He played my boyfriend "
    "in Chatroom \" . Boulter starred in the 2008 film Daylight Robbery , a diamond heist film about a "
    "group of twelve criminals conducting a raid against the Bank of England . Boulter worked on the "
    "film alongside Geoff Bell , Paul Nicholls and Vas Blackwood . \n"
)


def perplexity(model, tokenizer, text: str, stride: int = 512, max_length: int = 1024) -> tuple[float, int]:
    """Standard sliding-window perplexity, identical to HF's wikitext eval recipe.
    Returns (ppl, n_tokens_scored)."""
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
        # out.loss is averaged over unmasked labels. Convert to sum.
        n_unmasked = (tgt != -100).sum().item() - 1  # shift-by-one removes 1 target
        nll_sum += out.loss.float().item() * n_unmasked
        n_tokens += n_unmasked
        prev_end = end
        if end == seq_len:
            break
    ppl = math.exp(nll_sum / max(n_tokens, 1))
    return ppl, n_tokens


def main() -> None:
    print(f"[quality] loading {MODEL_ID}...")
    model, tok = load_model(MODEL_ID, mode="reference")

    print("[quality] computing reference PPL on wikitext sample...")
    t0 = time.time()
    ppl_ref, n_tok = perplexity(model, tok, WIKITEXT_SAMPLE)
    dt_ref = time.time() - t0
    print(f"  reference PPL = {ppl_ref:.4f}   ({n_tok} tokens, {dt_ref:.1f}s)")

    from bitnet_engine import _install_forward
    _install_forward(model, "triton")
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    print("[quality] computing Triton PPL on wikitext sample...")
    t0 = time.time()
    ppl_triton, _ = perplexity(model, tok, WIKITEXT_SAMPLE)
    dt_tri = time.time() - t0
    print(f"  Triton    PPL = {ppl_triton:.4f}   ({n_tok} tokens, {dt_tri:.1f}s)")

    delta = ppl_triton - ppl_ref
    rel = delta / ppl_ref * 100.0
    ok = abs(rel) < 1.0  # within 1% is essentially identical
    print()
    print("--------------------------------------------")
    print(f"Reference PPL   : {ppl_ref:.4f}")
    print(f"Triton PPL      : {ppl_triton:.4f}")
    print(f"Absolute delta  : {delta:+.4f}")
    print(f"Relative delta  : {rel:+.3f}%")
    print(f"Verdict         : {'PASS (within 1%)' if ok else 'FAIL (>1% degradation)'}")
    print("--------------------------------------------")


if __name__ == "__main__":
    main()
