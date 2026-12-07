"""Lab: compare training variants. Each = ensemble of K seeds (6 epochs, aug 3, dropout .2 unless overridden); reports mean single + ensemble greedy WER/CER on held-out."""
import json, random, sys, time, numpy as np, torch
from pathlib import Path
import dataset, train_residual as T
from common import TOKENS, CACHE as _C, DATA_ROOT, ErrAcc
import os
CACHE = Path(os.environ["LIP_CACHE"]) if os.environ.get("LIP_CACHE") else _C
torch.set_num_threads(8)
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
enc = T.make_tok(tokens); clips = dataset.load_clips(str(DATA_ROOT))
tr = T.load_items([c for c in clips if c["split"] == "train"], CACHE, enc, 3)
ev = T.load_items([c for c in clips if c["split"] in ("val", "test")], CACHE, enc, 0)
W, b = T.load_head(); ZS = T.Residual(W, b).eval()

class Res2(torch.nn.Module):
    """Variant adapter: n blocks, width bn, conv kernel k."""
    def __init__(self, bn=96, k=5, blocks=1, gate=False):
        super().__init__()
        self.downs = torch.nn.ModuleList([torch.nn.Linear(768, bn) for _ in range(blocks)])
        self.convs = torch.nn.ModuleList([torch.nn.Conv1d(bn, bn, k, padding=k // 2, groups=bn) for _ in range(blocks)])
        self.ups = torch.nn.ModuleList([torch.nn.Linear(bn, 768) for _ in range(blocks)])
        for u in self.ups: torch.nn.init.zeros_(u.weight); torch.nn.init.zeros_(u.bias)
        self.head = torch.nn.Linear(768, W.shape[0])
        with torch.no_grad(): self.head.weight.copy_(W); self.head.bias.copy_(b)
    def forward(self, x):
        for d, c, u in zip(self.downs, self.convs, self.ups):
            h = torch.nn.functional.gelu(d(x)); h = c(h.transpose(1, 2)).transpose(1, 2); x = x + u(torch.nn.functional.gelu(h))
        return torch.log_softmax(self.head(x), -1)

def stretch(x, f):    # feature-level time stretch by linear interpolation
    T0 = x.shape[0]; T1 = max(4, int(round(T0 / f)))
    return torch.nn.functional.interpolate(x.t()[None], size=T1, mode="linear", align_corners=False)[0].t()

def train(seed, cfg):
    random.seed(seed); torch.manual_seed(seed)
    m = Res2(cfg.get("bn", 96), cfg.get("k", 5), cfg.get("blocks", 1))
    head = list(m.head.parameters()); rest = [p for n, p in m.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([dict(params=rest, lr=cfg.get("lr", 3e-4)), dict(params=head, lr=cfg.get("hlr", 2e-5))], weight_decay=cfg.get("wd", 1e-2))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True); items = list(tr); kl = cfg.get("kl", 0)
    for ep in range(cfg.get("ep", 6)):
        m.train(); random.shuffle(items)
        for it in items:
            pool = [it["x"]] + (it["augs"] if cfg.get("aug", True) else [])
            x = random.choice(pool).clone()
            if cfg.get("fstretch"): x = stretch(x, random.uniform(0.8, 1.25))
            if len(x) < len(it["tgt"]) + 2: continue
            n = max(1, len(x) // 10); s = random.randrange(0, max(1, len(x) - n)); x[s:s + n] = 0
            if cfg.get("nmask", 0):    # extra time masks
                for _ in range(cfg["nmask"]):
                    n2 = max(1, len(x) // 12); s2 = random.randrange(0, max(1, len(x) - n2)); x[s2:s2 + n2] = 0
            x = torch.nn.functional.dropout(x + 0.02 * torch.randn_like(x), cfg.get("drop", 0.2))
            lp = m(x[None])[0]; loss = ctc(lp[:, None], torch.tensor(it["tgt"])[None], torch.tensor([len(lp)]), torch.tensor([len(it["tgt"])]))
            if kl:
                with torch.no_grad(): zp = ZS(x[None])[0]
                loss = loss + kl * torch.nn.functional.kl_div(lp, zp, log_target=True, reduction="batchmean")
            if torch.isfinite(loss): opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()

@torch.no_grad()
def evals(models):
    g1 = []; ge = ErrAcc()
    for mm in models: g1.append(ErrAcc())
    for it in ev:
        L = [mm(it["x"][None])[0] for mm in models]
        for a, l in zip(g1, L): a.add(it["text"], T.greedy(l, tokens))
        ge.add(it["text"], T.greedy(torch.logsumexp(torch.stack(L), 0), tokens))
    return np.mean([a.wer for a in g1]) * 100, np.mean([a.cer for a in g1]) * 100, ge.wer * 100, ge.cer * 100

VARIANTS = {
 "base": {},
 "noaug": {"aug": False},
 "bn192": {"bn": 192}, "bn48": {"bn": 48},
 "k9": {"k": 9}, "blocks2": {"blocks": 2},
 "kl0.3": {"kl": 0.3}, "kl1.0": {"kl": 1.0},
 "fstretch": {"fstretch": True},
 "nmask3": {"nmask": 3},
 "hlr1e-4": {"hlr": 1e-4}, "lr6e-4": {"lr": 6e-4}, "ep4": {"ep": 4}, "ep9": {"ep": 9},
 "drop0.4": {"drop": 0.4}, "wd0.1": {"wd": 0.1},
}
K = 3
names = sys.argv[1:] or list(VARIANTS)
for nm in names:
    t0 = time.time(); ms = [train(s, VARIANTS[nm]) for s in range(K)]
    a, c, ea, ec = evals(ms)
    print(f"{nm:10s} single WER {a:5.1f} CER {c:5.1f} | ensemble WER {ea:5.1f} CER {ec:5.1f} | {time.time()-t0:.0f}s", flush=True)
