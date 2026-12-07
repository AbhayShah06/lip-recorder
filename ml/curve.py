"""Learning curve: held-out error vs amount of training data and vs epochs (answers 'how much training is enough').
  python curve.py [--root <profile>] [--epochs 40]     -> prints a table; installs nothing."""
import argparse, json, random, sys
from pathlib import Path
import torch
import dataset
from common import TOKENS, CACHE
from train_residual import Residual, load_head, make_tok, load_items, evaluate, greedy

def main():
    ap = argparse.ArgumentParser(); dataset.add_args(ap)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
    enc = make_tok(tokens); clips = dataset.load_clips(a.root, a.include_tags, target=a.target)
    tr = load_items([c for c in clips if c["split"] == "train"], CACHE, enc); ev = load_items([c for c in clips if c["split"] in ("val", "test")], CACHE, enc)
    W, b = load_head(); base = evaluate(Residual(W, b), ev, tokens)
    print(f"train clips {len(tr)}, held-out {len(ev)}, zero-shot {base}", flush=True)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    for frac in (0.25, 0.5, 0.75, 1.0):
        random.seed(0); torch.manual_seed(0); sub = random.sample(tr, max(4, int(len(tr) * frac)))
        m = Residual(W, b); rest = [p for n, p in m.named_parameters() if not n.startswith("head")]
        opt = torch.optim.AdamW([dict(params=rest, lr=3e-4), dict(params=list(m.head.parameters()), lr=2e-5)], weight_decay=1e-2)
        hist = []
        for ep in range(1, a.epochs + 1):
            m.train(); random.shuffle(sub)
            for it in sub:
                x = it["x"].clone(); n = max(1, len(x) // 10); s = random.randrange(0, max(1, len(x) - n)); x[s:s + n] = 0; x = x + 0.02 * torch.randn_like(x)
                lp = m(x[None])[0]; loss = ctc(lp[:, None], torch.tensor(it["tgt"])[None], torch.tensor([len(lp)]), torch.tensor([len(it["tgt"])]))
                if torch.isfinite(loss): opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if ep % 5 == 0: e = evaluate(m, ev, tokens); hist.append((ep, e.wer, e.cer))
        bst = min(hist, key=lambda h: (h[2], h[1]))
        print(f"{len(sub):4d} clips ({int(frac*100)}%): best epoch {bst[0]:2d} WER {100*bst[1]:.1f}% CER {100*bst[2]:.1f}% | last epoch WER {100*hist[-1][1]:.1f}% | " + " ".join(f"{h[0]}:{100*h[1]:.0f}" for h in hist), flush=True)
if __name__ == "__main__": sys.exit(main())
