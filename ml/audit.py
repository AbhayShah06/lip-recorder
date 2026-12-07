"""Self-check of your own clips: does each video fit its label better than your other phrases do?

  python audit.py [--root <profile>]        (writes <profile>/audit.json)
Uses the ZERO-SHOT head (not your trained layer), so clips the model was trained on cannot hide a wrong label.
For every clip it scores the CTC fit of every distinct label in your set against that clip's features. A clip whose
own label ranks near the bottom (and some other phrase fits clearly better) is flagged as a likely mismatch.
The weak base model makes this a hint, not proof: it is shown on the Review tab for you to check."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
import dataset
from common import TOKENS, CACHE, norm_text, load_feat, atomic_json
from train_residual import load_head, make_tok

CHUNK = 64


def main():
    ap = argparse.ArgumentParser(); dataset.add_args(ap); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
    enc = make_tok(tokens)
    clips = dataset.load_clips(a.root, a.include_tags, target=a.target)
    its = []
    for c in clips:
        f = CACHE / f"{c['clip_id']}.npy"
        x = load_feat(f) if f.exists() else None
        t = enc(c["text"]) if c.get("text") else []
        if x is None or not t:
            continue
        its.append((c, torch.from_numpy(x.astype(np.float32)), norm_text(c["text"])))
    labels = sorted({n for _, _, n in its if n})
    lab_ids = {n: enc(n) for n in labels}
    used = sorted({0} | {t for v in lab_ids.values() for t in v})
    remap = {t: i for i, t in enumerate(used)}
    W, b = load_head()
    out = {}
    if len(labels) < 8:
        atomic_json(Path(a.root) / "audit.json", {"clips": {}, "note": "need at least 8 distinct phrases"}); print("too few phrases"); return 0
    with torch.no_grad():
        for n, (c, x, own) in enumerate(its):
            lp = torch.log_softmax(x @ W.T + b, -1)[:, used]                 # [T, U]
            T = lp.shape[0]; nll = np.full(len(labels), np.inf)
            for s in range(0, len(labels), CHUNK):
                part = labels[s:s + CHUNK]; tg = [[remap[t] for t in lab_ids[l]] for l in part]
                ok = [i for i, t in enumerate(tg) if len(t) <= T]
                if not ok:
                    continue
                tl = torch.tensor([len(tg[i]) for i in ok]); mx = int(tl.max())
                tt = torch.zeros(len(ok), mx, dtype=torch.long)
                for r, i in enumerate(ok):
                    tt[r, :len(tg[i])] = torch.tensor(tg[i])
                loss = torch.nn.functional.ctc_loss(lp[:, None].expand(T, len(ok), lp.shape[1]), tt, torch.full((len(ok),), T), tl,
                                                    blank=0, reduction="none", zero_infinity=True)
                for r, i in enumerate(ok):
                    nll[s + i] = float(loss[r]) / len(tg[i]) if float(loss[r]) > 0 else np.inf
            if own not in lab_ids or not np.isfinite(nll[labels.index(own)]):
                continue
            oi = labels.index(own); order = np.argsort(nll)
            rank = int(np.where(order == oi)[0][0]); best = labels[int(order[0])]
            out[c["clip_id"]] = dict(rank=rank, of=len(labels), worse_than=round(100 * (1 - rank / max(1, len(labels) - 1))),
                                     fits_better=round(100 * rank / max(1, len(labels) - 1)), best=best if rank > 0 else None,
                                     margin=round(float(nll[oi] - nll[order[0]]), 2))
            if n % 25 == 0:
                print(f"audit {n}/{len(its)}", flush=True)
    # flag: at least 10 other phrases fit better AND by a clear margin (own label is normally rank 0-3 on this closed set)
    cut = 10
    for v in out.values():
        v["flag"] = bool(v["rank"] >= cut and v["margin"] >= 1.0)
    atomic_json(Path(a.root) / "audit.json", {"version": 1, "n_phrases": len(labels), "cut": cut, "clips": out})
    print(f"audited {len(out)} clips, flagged {sum(v['flag'] for v in out.values())} (rank >= {cut})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
