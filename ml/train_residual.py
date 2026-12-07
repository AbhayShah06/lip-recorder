"""Personal residual adapter on top of the PRETRAINED head (starts identical to zero-shot, so it cannot start worse).

  python train_residual.py [--epochs 60] [--resume-from latest]
frozen encoder features (768) -> + zero-init bottleneck residual -> pretrained ctc_lo head (5049 SentencePiece) -> greedy CTC.
Continual refinement: each run starts from models/residual-latest.pt if present. A checkpoint is only installed when it
beats the zero-shot baseline on val+test (silent clips). Uses few CPU threads (--threads) to stay cool.
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, onnx, torch
from onnx import numpy_helper
import dataset
from common import ENC_FEAT, TOKENS, CACHE, MODELS, norm_text, ErrAcc, load_feat, atomic_save, atomic_json

BN = 96


def load_head():
    g = onnx.load(str(ENC_FEAT), load_external_data=False).graph
    ini = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    q = ini["onnx::MatMul_3535_quantized"].astype(np.float32)
    zp = ini["onnx::MatMul_3535_zero_point"].astype(np.float32)
    sc = ini["onnx::MatMul_3535_scale"].astype(np.float32)
    W = (q - zp[None]) * sc[None]                       # [768, 5049]
    return torch.from_numpy(W.T.copy()), torch.from_numpy(ini["ctc_lo.bias"].copy())


class Residual(torch.nn.Module):
    def __init__(self, W, b):
        super().__init__()
        self.down = torch.nn.Linear(768, BN)
        self.conv = torch.nn.Conv1d(BN, BN, 5, padding=2, groups=BN)
        self.up = torch.nn.Linear(BN, 768)
        torch.nn.init.zeros_(self.up.weight); torch.nn.init.zeros_(self.up.bias)   # identity at start
        self.head = torch.nn.Linear(768, W.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(W); self.head.bias.copy_(b)

    def forward(self, x):                                  # [B,T,768]
        h = torch.nn.functional.gelu(self.down(x))
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return torch.log_softmax(self.head(x + self.up(torch.nn.functional.gelu(h))), -1)


def make_tok(tokens):
    """greedy longest-match tokenizer over the SentencePiece piece list (CTC targets only)."""
    idx = {t: i for i, t in enumerate(tokens)}
    mx = max(len(t) for t in tokens)
    def enc(text):
        s = "▁" + norm_text(text).upper().replace(" ", "▁")
        out, i = [], 0
        while i < len(s):
            for n in range(min(mx, len(s) - i), 0, -1):
                if s[i:i + n] in idx:
                    out.append(idx[s[i:i + n]]); i += n; break
            else:
                i += 1
        return out
    return enc


def greedy(lp, tokens):
    ids = lp.argmax(-1); out, prev = [], -1; eos = len(tokens) - 1
    for i in ids.tolist():
        if i != prev and i != 0 and i != eos:
            out.append(tokens[i])
        prev = i
    return "".join(out).replace("▁", " ").strip().lower()


def load_items(clips, cache, enc, aug=0):
    its = []
    for c in clips:
        f = cache / f"{c['clip_id']}.npy"
        x = load_feat(f) if f.exists() else None
        tgt = enc(c["text"])
        if x is None or not tgt or len(x) < len(tgt):
            continue
        augs = []
        for k in range(1, aug + 1):
            fa = cache / f"{c['clip_id']}__aug{k}.npy"
            xa = load_feat(fa) if fa.exists() else None
            if xa is not None and len(xa) >= len(tgt):
                augs.append(torch.from_numpy(xa.astype(np.float32)))
        its.append(dict(x=torch.from_numpy(x.astype(np.float32)), tgt=tgt, text=norm_text(c["text"]), augs=augs))
    return its


@torch.no_grad()
def evaluate(m, items, tokens):
    m.eval(); acc = ErrAcc()
    for it in items:
        acc.add(it["text"], greedy(m(it["x"][None])[0], tokens))
    return acc


class Ens(torch.nn.Module):
    """Average of several Residual models in probability space (log-mean-exp of log-probs)."""
    def __init__(self, ms):
        super().__init__(); self.ms = torch.nn.ModuleList(ms)

    def forward(self, x):
        return torch.logsumexp(torch.stack([m(x) for m in self.ms]), 0) - float(np.log(len(self.ms)))


def _fit(a, tr, W, b, label, lo, hi):
    """Train a.ens seeds on tr (fixed epochs); progress is reported as lo..hi percent."""
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True); ms = []
    for seed in range(a.ens):
        random.seed(a.seed + seed); torch.manual_seed(a.seed + seed)
        m = Residual(W, b)
        opt = torch.optim.AdamW([dict(params=[p for n, p in m.named_parameters() if not n.startswith("head")], lr=a.lr), dict(params=list(m.head.parameters()), lr=a.head_lr)], weight_decay=a.wd)
        items = list(tr)
        for ep in range(a.epochs):
            m.train(); random.shuffle(items)
            for it in items:
                x = random.choice([it["x"]] + it["augs"]).clone(); n = max(1, len(x) // 10); st = random.randrange(0, max(1, len(x) - n)); x[st:st + n] = 0
                x = x + 0.02 * torch.randn_like(x)
                if a.drop: x = torch.nn.functional.dropout(x, a.drop)
                lp = m(x[None])[0]; loss = ctc(lp[:, None], torch.tensor(it["tgt"])[None], torch.tensor([len(lp)]), torch.tensor([len(it["tgt"])]))
                if torch.isfinite(loss):
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval(); ms.append(m)
        print(f"{label} seed {seed + 1}/{a.ens} trained | {lo + (hi - lo) * (seed + 1) // a.ens}%", flush=True)
    return Ens(ms).eval(), ms


def run_ensemble(a, tr, ev, tokens, W, b, base, models, ev_full=None):
    t0 = time.time()
    ens, ms = _fit(a, tr, W, b, "check", 0, 50 if ev_full else 100); best = evaluate(ens, ev, tokens)
    print(f"ensemble of {a.ens} held-out: {best} vs zero-shot {base} ({time.time()-t0:.0f} s)", flush=True)
    if a.no_install:
        print("RESULT (experiment, not installed)", flush=True); return 0
    if not (best.cer, best.wer) < (base.cer, base.wer):
        print("RESULT: no improvement over zero-shot; nothing installed (more data needed).", flush=True); return 0
    if ev_full:     # same recipe, now also learning from the held-out clips: this is the model that gets installed
        ens, ms = _fit(a, list(tr) + list(ev_full), W, b, "final", 50, 100)
        print(f"final ensemble trained on {len(tr) + len(ev_full)} clips (held-out score above is from the train-only run)", flush=True)
    name = f"residual-{time.strftime('%Y%m%d-%H%M%S')}.pt"
    payload = dict(state=ms[0].state_dict(), states=[m.state_dict() for m in ms], kind="residual", bn=BN,
                   val=dict(wer=best.wer, cer=best.cer, n=best.n), zero_shot=dict(wer=base.wer, cer=base.cer, n=base.n))
    atomic_save(models / name, lambda f: torch.save(payload, f))
    atomic_save(models / "residual-latest.pt", lambda f: torch.save(payload, f))
    atomic_json(models / "residual.json", dict(checkpoint=name, val=payload["val"], zero_shot=payload["zero_shot"]))
    print(f"RESULT: installed {name}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dataset.add_args(ap)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=3, help="stop after this many evals (every 5 epochs) without a new best"); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=2e-5); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fresh", action="store_true", help="ignore the previous residual checkpoint")
    ap.add_argument("--aug", type=int, default=0, help="use up to this many cached augmented feature variants per train clip (see extract_features.py --aug)")
    ap.add_argument("--no-install", action="store_true", help="experiment only: never write checkpoints")
    ap.add_argument("--ens", type=int, default=0, help="train this many seeds for a fixed --epochs and average their probabilities (more robust than one early-stopped model)")
    ap.add_argument("--all-data", action="store_true", help="with --ens: after the held-out check passes, retrain the ensemble on train+held-out clips (same recipe, ~15%% more data) and install that")
    ap.add_argument("--eval-every", type=int, default=5); ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--bn", type=int, default=0); ap.add_argument("--wd", type=float, default=1e-2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); random.seed(a.seed); torch.manual_seed(a.seed)
    global BN
    if a.bn: BN = a.bn
    models = Path(MODELS); models.mkdir(parents=True, exist_ok=True)
    tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
    enc = make_tok(tokens)
    clips = dataset.load_clips(a.root, a.include_tags, target=a.target)
    tr = load_items([c for c in clips if c["split"] == "train"], CACHE, enc, a.aug)
    ev = load_items([c for c in clips if c["split"] in ("val", "test")], CACHE, enc)
    if not tr or not ev:
        print(f"ERROR: need train ({len(tr)}) and val/test ({len(ev)}) features; run extract_features.py", flush=True); return 2
    W, b = load_head(); m = Residual(W, b)
    base = evaluate(m, ev, tokens)              # identical to zero-shot by construction
    print(f"baseline (zero-shot) on {len(ev)} held-out clips: {base}", flush=True)
    if a.ens > 1:
        ev_full = load_items([c for c in clips if c["split"] in ("val", "test")], CACHE, enc, a.aug) if a.all_data else None
        return run_ensemble(a, tr, ev, tokens, W, b, base, models, ev_full)
    last = models / "residual-latest.pt"
    if last.exists() and not a.fresh:
        try:
            ck = torch.load(last, map_location="cpu", weights_only=False); m.load_state_dict(ck["state"])
            print("continuing from previous residual checkpoint", flush=True)
        except Exception as e:
            print(f"previous checkpoint unusable ({type(e).__name__}); starting from zero-shot", flush=True)
    head_p = list(m.head.parameters()); rest = [p for n, p in m.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([dict(params=rest, lr=a.lr), dict(params=head_p, lr=a.head_lr)], weight_decay=a.wd)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    best = evaluate(m, ev, tokens); best_state = {k: v.clone() for k, v in m.state_dict().items()}
    t0 = time.time(); stale = 0
    for ep in range(1, a.epochs + 1):
        m.train(); random.shuffle(tr); tot = 0
        for it in tr:
            x = random.choice([it["x"]] + it["augs"]).clone() if it["augs"] else it["x"].clone()
            n = max(1, len(x) // 10); s = random.randrange(0, max(1, len(x) - n)); x[s:s + n] = 0   # time mask
            x = x + 0.02 * torch.randn_like(x)
            if a.drop: x = torch.nn.functional.dropout(x, a.drop)
            lp = m(x[None])[0]
            loss = ctc(lp[:, None], torch.tensor(it["tgt"])[None], torch.tensor([len(lp)]), torch.tensor([len(it["tgt"])]))
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += float(loss)
        if ep % a.eval_every == 0 or ep == a.epochs:
            acc = evaluate(m, ev, tokens)
            print(f"ep {ep:3d} loss {tot/len(tr):.3f} | held-out {acc} | train {evaluate(m, tr[:20], tokens)} | {100*ep//a.epochs}%", flush=True)
            if (acc.cer, acc.wer) < (best.cer, best.wer):
                best = acc; best_state = {k: v.clone() for k, v in m.state_dict().items()}; stale = 0
            else:
                stale += 1
                if stale >= a.patience:
                    print(f"early stop at epoch {ep} (no new best for {a.patience} checks)", flush=True); break
    improved = (best.cer, best.wer) < (base.cer, base.wer)
    print(f"best held-out: {best} vs zero-shot {base} ({time.time()-t0:.0f} s)", flush=True)
    if a.no_install:
        print("RESULT (experiment, not installed)", flush=True); return 0
    if not improved:
        print("RESULT: no improvement over zero-shot; nothing installed (more data needed).", flush=True); return 0
    name = f"residual-{time.strftime('%Y%m%d-%H%M%S')}.pt"
    payload = dict(state=best_state, kind="residual", bn=BN, val=dict(wer=best.wer, cer=best.cer, n=best.n),
                   zero_shot=dict(wer=base.wer, cer=base.cer, n=base.n))
    atomic_save(models / name, lambda f: torch.save(payload, f))
    atomic_save(last, lambda f: torch.save(payload, f))
    atomic_json(models / "residual.json", dict(checkpoint=name, val=payload["val"], zero_shot=payload["zero_shot"]))
    print(f"RESULT: installed {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
