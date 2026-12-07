"""Tier B: fine-tune the TOP Conformer blocks of the pretrained Auto-AVSR visual encoder on the user's silent clips.

  LIP_PROFILE_DIR=<profile> python train_finetune.py --blocks 3 --mode full   [--mode lora] [--epochs 12] [--max-minutes 20]

Pipeline: cached mouth crops -> frozen PyTorch stem + first (12-N) Conformer blocks (run ONCE per clip/augment variant and cached
under ml/experiments/) -> N trainable top blocks (full fine-tune or LoRA) + after_norm -> personal Residual adapter -> CTC head
(5049 SentencePiece, same tokenizer + CTCLoss as train_residual.py). Residual + head start from the profile's deployed
residual-latest.pt (read-only), so the starting point equals the current model. Epoch selection uses VAL only; TEST is reported once.
Read-only on the profile; outputs go ONLY to ml/models/finetune-<stamp>.{pt,json} and ml/experiments/.
"""
import argparse, json, math, random, sys, time, zlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import dataset, vsr_pt
from common import CACHE, MODELS, TOKENS, ML, norm_text, ErrAcc, load_feat, stamp, atomic_save, atomic_json
import train_residual as tr_res
from extract_features import augment
from encoder import center_crop

PT = ML / "models" / vsr_pt.PT_DIR_NAME / "model.pth"
EXP = ML / "experiments"


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base; self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r)); self.s = alpha / r
        for p in base.parameters(): p.requires_grad = False

    def forward(self, x): return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.s


def add_lora(block, r):
    for att in ("linear_q", "linear_k", "linear_v", "linear_out"):
        setattr(block.self_attn, att, LoRALinear(getattr(block.self_attn, att), r))
    for ff in (block.feed_forward, block.feed_forward_macaron):
        ff.w_1 = LoRALinear(ff.w_1, r); ff.w_2 = LoRALinear(ff.w_2, r)


@torch.no_grad()
def hidden_at(model, crops, lo_blocks):
    c = center_crop(crops)
    return model.run_blocks(model.stem(vsr_pt.preprocess(c)), 0, lo_blocks)[0]       # [T,768]


class Net(nn.Module):
    def __init__(self, model, nb, mode, rank, residual):
        super().__init__()
        self.lo = 12 - nb
        self.blocks = nn.ModuleList(model.encoders[self.lo:]); self.after_norm = model.after_norm
        for p in self.parameters(): p.requires_grad = False
        if mode == "lora":
            for b in self.blocks: add_lora(b, rank)
            for n, p in self.blocks.named_parameters():
                if n.endswith((".A", ".B")): p.requires_grad = True
        else:
            for p in self.blocks.parameters(): p.requires_grad = True
            for p in self.after_norm.parameters(): p.requires_grad = True
        self.res = residual

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d): m.eval()      # frozen running stats (batch size 1 clips)
        return self

    def forward(self, h):                                   # [B,T,768] hidden after block lo
        pos = vsr_pt.rel_pos_emb(h.shape[1])
        for b in self.blocks: h = b(h, pos)
        return self.res(self.after_norm(h))


def build_items(clips, model, enc, nb, naug, cache, tag):
    """Per clip: list of cached hidden states (orig + augmented). Cached on disk (fp16) in ml/experiments."""
    EXP.mkdir(exist_ok=True)
    out = []; t0 = time.time()
    for i, c in enumerate(clips):
        cid = c["clip_id"]; tgt = enc(c["text"]); f = load_feat(cache / f"{cid}.npy")
        z = cache / "crops" / f"{cid}.npz"
        if f is None or not tgt or len(f) < len(tgt) or not z.exists():
            continue
        crops = np.load(z)["crops"]
        hs = []
        for k in range(0, naug + 1):
            p = EXP / f"hid_{tag}_{nb}_{cid}_{k}.npy"
            if p.exists():
                h = torch.from_numpy(np.load(p).astype(np.float32))
            else:
                x = crops if k == 0 else augment(crops, zlib.crc32(f"{cid}/{k}".encode()))
                h = hidden_at(model, x, 12 - nb)
                np.save(p, h.numpy().astype(np.float16))
            hs.append(h)
        out.append(dict(hs=hs, tgt=tgt, text=norm_text(c["text"]), x=torch.from_numpy(f), cid=cid))
        if (i + 1) % 25 == 0: print(f"  [{tag}] hidden {i+1}/{len(clips)} ({time.time()-t0:.0f}s)", flush=True)
        if naug == 0: pass
    return out


@torch.no_grad()
def evaluate(net, items, tokens):
    net.eval(); acc = ErrAcc()
    for it in items:
        acc.add(it["text"], tr_res.greedy(net(it["hs"][0][None])[0], tokens))
    return acc


def fmt(a): return dict(wer=round(a.wer, 4), cer=round(a.cer, 4), n=a.n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dataset.add_args(ap)
    ap.add_argument("--blocks", type=int, default=3); ap.add_argument("--mode", choices=["full", "lora"], default="full")
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--aug", type=int, default=2, help="augmented variants per train clip")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--max-minutes", type=float, default=20)
    ap.add_argument("--lr-blocks", type=float, default=2e-5); ap.add_argument("--lr-res", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-5); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fresh-residual", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed)
    tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
    enc = tr_res.make_tok(tokens)
    clips = dataset.load_clips(a.root, a.include_tags, target=a.target)
    split = lambda s: [c for c in clips if c["split"] in s]
    model = vsr_pt.load_pretrained(PT)
    for p in model.parameters(): p.requires_grad = False

    # ---- baseline: the deployed residual on the ONNX int8 cached features, same clips, same greedy decoder
    W, b = tr_res.load_head(); base_res = tr_res.Residual(W, b)
    last = MODELS / "residual-latest.pt"
    ck = None
    if last.exists() and not a.fresh_residual:
        ck = torch.load(last, map_location="cpu", weights_only=True); base_res.load_state_dict(ck["state"])
    base_res.eval()
    def base_eval(cl):
        its = tr_res.load_items(cl, CACHE, enc); return tr_res.evaluate(base_res, its, tokens)
    B = {"val": base_eval(split(("val",))), "test": base_eval(split(("test",))), "pooled": base_eval(split(("val", "test")))}
    print("BASELINE (deployed residual, ONNX int8 feats): " + " | ".join(f"{k} {v}" for k, v in B.items()), flush=True)

    t0 = time.time()
    tr_items = build_items(split(("train",)), model, enc, a.blocks, a.aug, CACHE, "train")
    va = build_items(split(("val",)), model, enc, a.blocks, 0, CACHE, "val")
    te = build_items(split(("test",)), model, enc, a.blocks, 0, CACHE, "test")
    print(f"items: train {len(tr_items)} val {len(va)} test {len(te)} (hidden-state precompute {time.time()-t0:.0f}s)", flush=True)

    import copy
    res = tr_res.Residual(W, b)
    if ck is not None: res.load_state_dict(ck["state"])
    net = Net(copy.deepcopy(model), a.blocks, a.mode, a.rank, res)
    del model
    ntrain = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"mode={a.mode} blocks={a.blocks} trainable params {ntrain/1e6:.2f}M", flush=True)
    start = {"val": evaluate(net, va, tokens), "test": evaluate(net, te, tokens)}
    print(f"start (PyTorch fp32 encoder + deployed residual): val {start['val']} | test {start['test']}", flush=True)

    groups = [dict(params=[p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("res")], lr=a.lr_blocks),
              dict(params=[p for n, p in net.res.named_parameters() if not n.startswith("head")], lr=a.lr_res),
              dict(params=list(net.res.head.parameters()), lr=a.lr_head)]
    for p in net.res.parameters(): p.requires_grad = True
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best = start["val"]; best_ep = 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
    hist = []; t_start = time.time()
    for ep in range(1, a.epochs + 1):
        net.train(); random.shuffle(tr_items); tot = 0.0; n = 0
        opt.zero_grad()
        for i, it in enumerate(tr_items):
            h = random.choice(it["hs"]).clone()
            L = len(h); m = max(1, L // 10); s = random.randrange(0, max(1, L - m)); h[s:s + m] = h.mean(0)   # time mask
            lp = net(h[None])[0]
            loss = ctc(lp[:, None], torch.tensor(it["tgt"])[None], torch.tensor([len(lp)]), torch.tensor([len(it["tgt"])]))
            if not torch.isfinite(loss): continue
            (loss / a.accum).backward(); tot += float(loss); n += 1
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0); opt.step(); opt.zero_grad()
        v = evaluate(net, va, tokens)
        hist.append(dict(epoch=ep, loss=round(tot / max(n, 1), 3), val=fmt(v)))
        flag = ""
        if (v.cer, v.wer) < (best.cer, best.wer):
            best, best_ep = v, ep; best_state = {k: x.clone() for k, x in net.state_dict().items()}; flag = " *"
        print(f"ep {ep:2d} loss {tot/max(n,1):.3f} | val {v}{flag} | {time.time()-t_start:.0f}s", flush=True)
        if (time.time() - t_start) / 60 > a.max_minutes:
            print("time box reached", flush=True); break
    net.load_state_dict(best_state)
    fin = {"val": evaluate(net, va, tokens), "test": evaluate(net, te, tokens), "pooled": evaluate(net, va + te, tokens)}
    print(f"FINAL (best epoch {best_ep} chosen on VAL): " + " | ".join(f"{k} {v}" for k, v in fin.items()), flush=True)
    print("BASELINE: " + " | ".join(f"{k} {v}" for k, v in B.items()), flush=True)
    name = f"finetune-{stamp()}"
    cfg = dict(blocks=a.blocks, mode=a.mode, rank=a.rank, aug=a.aug, epochs_run=len(hist), best_epoch=best_ep, lr_blocks=a.lr_blocks,
               lr_res=a.lr_res, lr_head=a.lr_head, accum=a.accum, seed=a.seed, base="LRS3_V_WER19.1 official PyTorch",
               first_trainable_block=12 - a.blocks)
    tsd = {k: v for k, v in best_state.items()}          # blocks + after_norm + residual (frozen stem is the official checkpoint)
    atomic_save(ML / "models" / f"{name}.pt", lambda f: torch.save(dict(state=tsd, cfg=cfg), f))
    atomic_json(ML / "models" / f"{name}.json", dict(cfg=cfg, baseline={k: fmt(v) for k, v in B.items()},
                                                   start_pt_fp32={k: fmt(v) for k, v in start.items()},
                                                   final={k: fmt(v) for k, v in fin.items()}, history=hist))
    print("saved", name, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
