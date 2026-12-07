"""Experiment: ensemble of K seeds (averaged log-probs) vs single models, fixed epochs, greedy + LM decode on held-out."""
import json, random, sys, time, numpy as np, torch
from pathlib import Path
import dataset
from common import TOKENS, CACHE, norm_text, ErrAcc
import train_residual as T
import ctc_lm
K = int(sys.argv[1]) if len(sys.argv) > 1 else 5; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 6
torch.set_num_threads(8)
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
enc = T.make_tok(tokens)
clips = dataset.load_clips(dataset.DATA_ROOT if hasattr(dataset, "DATA_ROOT") else None) if False else None
from common import DATA_ROOT
clips = dataset.load_clips(str(DATA_ROOT))
tr = T.load_items([c for c in clips if c["split"] == "train"], CACHE, enc, 3)
ev = T.load_items([c for c in clips if c["split"] in ("val", "test")], CACHE, enc, 0)
W, b = T.load_head()
def train(seed, drop=0.2):
    random.seed(seed); torch.manual_seed(seed)
    m = T.Residual(W, b); head = list(m.head.parameters()); rest = [p for n, p in m.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([dict(params=rest, lr=3e-4), dict(params=head, lr=2e-5)], weight_decay=1e-2)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True); items = list(tr)
    for ep in range(EP):
        m.train(); random.shuffle(items)
        for it in items:
            x = random.choice([it["x"]] + it["augs"]).clone(); n = max(1, len(x) // 10); s = random.randrange(0, max(1, len(x) - n)); x[s:s + n] = 0
            x = torch.nn.functional.dropout(x + 0.02 * torch.randn_like(x), drop)
            lp = m(x[None])[0]; loss = ctc(lp[:, None], torch.tensor(it["tgt"])[None], torch.tensor([len(lp)]), torch.tensor([len(it["tgt"])]))
            if torch.isfinite(loss): opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); return m
models = []
for s in range(K):
    t0 = time.time(); models.append(train(s)); print(f"seed {s} trained {time.time()-t0:.0f}s", flush=True)
lm = None
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live")); import model as LM
    lm = LM.build_profile_lm(str(DATA_ROOT)); P = LM.LM_PARAMS
except Exception as e: print("no LM", e)
@torch.no_grad()
def lps(it): return [m(it["x"][None])[0] for m in models]
def score(fn):
    g = ErrAcc(); l = ErrAcc()
    for it in ev:
        lp = fn(it); g.add(it["text"], T.greedy(lp, tokens))
        if lm: l.add(it["text"], ctc_lm.decode(lp.numpy(), tokens, lm, **P) or T.greedy(lp, tokens))
    return g, l
for i in range(K):
    g, l = score(lambda it, i=i: models[i](it["x"][None])[0].detach()); print(f"single seed {i}: greedy {g} | LM {l}", flush=True)
def ens(it):
    with torch.no_grad(): L = torch.stack(lps(it)); return torch.logsumexp(L, 0) - np.log(len(models))
g, l = score(ens); print(f"ENSEMBLE of {K}: greedy {g} | LM {l}", flush=True)
