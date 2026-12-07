"""Experiment: snap the free decode to the nearest known phrase (personal bank) when its CTC fit is close to the free hypothesis.
Regime B = the spoken phrase IS in the bank (repeats / favourites). Regime A = it is NOT (new sentences): snapping must not hurt there."""
import pickle, json, numpy as np, torch, sys
from pathlib import Path
import dataset
from common import TOKENS, DATA_ROOT, norm_text, wer_counts
from train_residual import make_tok
import ctc_lm
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
enc = make_tok(tokens); pool = pickle.load(open("exp_pool.pkl", "rb"))
bank_all = sorted({*ctc_lm.load_corpus(str(DATA_ROOT / "personal-phrases.txt")), *[norm_text(c["text"]) for c in dataset.load_clips(str(DATA_ROOT)) if c["split"] == "train"]})
refs = {p["ref"] for p in pool}
def nll(lp, text):
    t = enc(text)
    if not t or len(t) > len(lp): return 1e9
    l = torch.nn.functional.ctc_loss(torch.from_numpy(lp)[:, None], torch.tensor([t]), torch.tensor([len(lp)]), torch.tensor([len(t)]), blank=0, reduction="sum", zero_infinity=True)
    return float(l) / len(t)
def run(bank, margins, keep):
    rows = []
    for p in [q for q in pool if keep(q['ref'])]:
        lp = p["lp"]; free = p["nb"][0][0]; nf = nll(lp, free)
        sc = [(nll(lp, b), b) for b in bank]; nb, bb = min(sc)
        rows.append((p["ref"], free, nf, nb, bb))
    out = {}
    for mg in margins:
        hy = [bb if nb <= nf + mg else fr for (r, fr, nf, nb, bb) in rows]
        e = sum(wer_counts(r, h)[0] for (r, *_), h in zip(rows, hy)); n = sum(wer_counts(r, h)[1] for (r, *_), h in zip(rows, hy))
        out[mg] = (100 * e / n, sum(h != fr for h, (r, fr, *_) in zip(hy, rows)))
    return out
M = [-9, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
inB = [p for p in pool if p["ref"] in bank_all]; print(f"pool {len(pool)}; refs present in the bank (regime B): {len(inB)}", flush=True)
bankA = [b for b in bank_all if b not in refs]
print(f"clips: A={len(pool)-len(inB)} (phrase not in bank), B={len(inB)} (in bank)")
print("margin | A: phrase NOT in bank (WER%, #snapped) | B: bank has it (WER%, #snapped)")
inset = {p['ref'] for p in inB}
A = run(bankA, M, lambda r: r not in inset); B = run(bank_all, M, lambda r: r in inset)
for mg in M: print(f"{mg:6} | {A[mg][0]:5.1f} {A[mg][1]:3d}            | {B[mg][0]:5.1f} {B[mg][1]:3d}")
