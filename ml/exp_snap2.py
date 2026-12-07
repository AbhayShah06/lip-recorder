"""Snap-rule tuning on the CURRENT (ensemble) model: held-out clips, regime A (phrase not in bank) vs B (phrase in bank)."""
import sys, json, os, numpy as np, torch, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live"))
import dataset, ctc_lm, train_residual as T
from common import TOKENS, CACHE, DATA_ROOT, norm_text, wer_counts
import model as LM
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
enc = T.make_tok(tokens); torch.set_num_threads(8)
ptr = json.load(open(DATA_ROOT / "models" / "residual.json", encoding="utf-8-sig")); ck = torch.load(DATA_ROOT / "models" / ptr["checkpoint"], map_location="cpu", weights_only=False)
def one(st): r = T.Residual(torch.zeros(5049, 768), torch.zeros(5049)); r.load_state_dict(st); return r.eval()
m = T.Ens([one(s) for s in ck["states"]]).eval()
P = str(DATA_ROOT); lm = LM.build_profile_lm(P); bank = LM.build_bank(P, enc)
clips = dataset.load_clips(P); ev = T.load_items([c for c in clips if c["split"] in ("val", "test")], CACHE, enc, 0)
def nll(lp, t):
    i = enc(t)
    if not i or len(i) > len(lp): return 1e9
    return float(torch.nn.functional.ctc_loss(torch.from_numpy(lp)[:, None], torch.tensor([i]), torch.tensor([len(lp)]), torch.tensor([len(i)]), blank=0, reduction="sum", zero_infinity=True)) / len(i)
rows = []
for it in ev:
    with torch.no_grad(): lp = m(it["x"][None])[0].numpy()
    free = ctc_lm.decode(lp, tokens, lm, **LM.LM_PARAMS) or T.greedy(torch.from_numpy(lp), tokens)
    nf = nll(lp, free); ref = it["text"]
    sc = sorted((nll(lp, b), b) for b in bank.texts if len(enc(b)) <= len(lp))
    inB = sc[0] if sc else (1e9, "")
    # regime A: drop every bank entry that is the ref or contains/is contained by it (clause pieces of the same line)
    scA = [(a, b) for a, b in sc if not (b == ref or b in ref or ref in b)]
    inA = scA[0] if scA else (1e9, "")
    rows.append(dict(ref=ref, free=free, nf=nf, nfw=len(free.split()), B=inB, A=inA))
pickle.dump(rows, open("exp_snap2.pkl", "wb"))
def wer(hyps): e = sum(wer_counts(r["ref"], h)[0] for r, h in zip(rows, hyps)); n = sum(wer_counts(r["ref"], h)[1] for r in rows for h in [0]); return 100 * e / max(1, sum(wer_counts(r["ref"], "x")[1] for r in rows))
print("free-only WER %.1f" % wer([r["free"] for r in rows]))
inbank = [r for r in rows if r["ref"] in set(bank.texts)]
print("clips", len(rows), "ref in bank:", len(inbank))
for mg in [0, 0.5, 1, 1.5, 2, 3, 4]:
    for minw in [0, 3]:
        def pick(r, reg):
            c = r[reg]; return c[1] if (c[0] <= r["nf"] + mg and r["nfw"] >= minw and c[1] != r["free"]) else r["free"]
        print(f"margin {mg:3} minfreewords {minw}: A(new phrases) {wer([pick(r,'A') for r in rows]):5.1f} | B(known phrases) {wer([pick(r,'B') for r in rows]):5.1f}")
