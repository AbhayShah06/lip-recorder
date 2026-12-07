"""Train the personal adapter + char-CTC head on cached features. Silent takes can be weighted up.

  python train_adapter.py --epochs 40 --silent-weight 2.0
Reports val WER/CER overall and for spoken vs silent clips every epoch; saves the best checkpoint to
<models>/adapter-<timestamp>.pt and updates <models>/latest.json (both atomically, only if weights are finite).

Safety: samples whose CTC target cannot fit in the output frames are skipped and reported; NaN/Inf loss or
gradients skip the batch (abort after --max-bad-batches in a row); gradients are clipped; --resume continues from
<models>/last.pt; --deterministic trades speed for reproducibility.
"""
import argparse, math, random, sys
from pathlib import Path
import numpy as np, torch
from common import (CACHE, MODELS, VOCAB, FEAT_DIM, MIN_FRAMES, encode_text, ErrAcc, stamp, norm_text,
                    BatchStats, atomic_save, atomic_json, load_feat)
import dataset
from adapter import Adapter
from lm import WordLM, load_hotwords, beam_decode, greedy_decode

UP = 2   # adapter upsamples 25 -> 50 fps


def ctc_min_frames(tgt):
    """CTC needs one output frame per label plus one blank between repeated labels."""
    return len(tgt) + sum(1 for a, b in zip(tgt, tgt[1:]) if a == b)


def load_split(clips, cache, with_aug, stats=None):
    """Load + validate cached features into memory (float16). Corrupt cache entries are deleted; samples that
    cannot be trained on (no features, empty/too-short, CTC input shorter than target) are skipped and reported."""
    items = []
    for c in clips:
        cid = c.get("clip_id", "?")
        base = cache / f"{cid}.npy"
        if not base.exists():
            continue                       # not extracted yet: not an error, extract_features reports it
        tgt = encode_text(c.get("text", ""))
        if not tgt:
            if stats: stats.skip(cid, "label text has no usable characters")
            continue
        vs = [base] + (sorted(cache.glob(f"{cid}__aug*.npy")) if with_aug else [])
        feats = []
        for f in vs:
            x = load_feat(f)               # None if corrupt (file deleted so extract_features regenerates it)
            if x is None:
                if stats and f == base: stats.skip(cid, "cached features corrupt (deleted; re-run extract_features)")
                continue
            if len(x) < MIN_FRAMES:
                if stats and f == base: stats.skip(cid, f"only {len(x)} frames")
                continue
            if len(x) * UP < ctc_min_frames(tgt):
                if stats: stats.skip(f"{cid}" + ("" if f == base else f"/{f.stem.split('__')[-1]}"),
                                      f"CTC input too short: {len(x) * UP} frames < {ctc_min_frames(tgt)} needed for the text")
                continue
            feats.append(x.astype(np.float16))
        if not feats:
            continue
        items.append(dict(c=c, feats=feats, tgt=tgt, kind=c["kind"], text=norm_text(c["text"])))
    return items


def batchify(items, train, silent_w):
    xs, ys, w = [], [], []
    for it in items:
        x = torch.from_numpy((random.choice(it["feats"]) if train else it["feats"][0]).astype(np.float32))
        if train:   # time masking (cheap SpecAugment)
            for _ in range(2):
                n = max(1, len(x) // 10); s = random.randrange(0, max(1, len(x) - n)); x[s:s + n] = 0
        xs.append(x); ys.append(torch.tensor(it["tgt"])); w.append(silent_w if it["kind"] == "silent" else 1.0)
    lens = torch.tensor([len(x) for x in xs])
    X = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    return X, lens, ys, torch.tensor(w)


def weights_finite(model):
    return all(torch.isfinite(p).all() for p in model.state_dict().values() if p.is_floating_point())


def train_step(model, opt, ctc, X, lens, ys, w, clip=5.0):
    """One optimisation step. Returns (loss or None, status) with status in ok|nan_loss|nan_grad."""
    lp, ol = model(X, lens)
    tl = torch.tensor([len(y) for y in ys])
    loss = (ctc(lp.transpose(0, 1), torch.cat(ys), ol, tl) / tl.clamp(min=1) * w).sum() / w.sum()
    if not torch.isfinite(loss):
        opt.zero_grad(set_to_none=True)
        return None, "nan_loss"
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    if not torch.isfinite(gn):
        opt.zero_grad(set_to_none=True)
        return None, "nan_grad"
    opt.step()
    return float(loss.item()), "ok"


@torch.no_grad()
def evaluate(model, items, lm=None, bs=16):
    model.eval()
    acc = {"all": ErrAcc(), "spoken": ErrAcc(), "silent": ErrAcc()}
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        X, lens, _, _ = batchify(chunk, False, 1.0)
        lp, ol = model(X, lens)
        for j, it in enumerate(chunk):
            l = lp[j, :ol[j]].numpy()
            if not np.isfinite(l).all():
                hyp = ""                                  # NaN output counts as a total miss, never a crash
            else:
                hyp = beam_decode(l, lm, beam=8)["text"] if lm else greedy_decode(l)
            for k in ("all", it["kind"]):
                acc[k].add(it["text"], hyp)
    return acc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dataset.add_args(ap)
    ap.add_argument("--cache", default=str(CACHE)); ap.add_argument("--models", default=str(MODELS))
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--silent-weight", type=float, default=2.0, help="loss weight of silent takes (try 2.0-3.0)")
    ap.add_argument("--use-aug", action="store_true", help="also sample cached __augK variants")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true", help="fully reproducible (slower)")
    ap.add_argument("--max-bad-batches", type=int, default=20, help="abort after this many consecutive NaN/Inf batches")
    ap.add_argument("--max-fail-frac", type=float, default=0.2, help="exit non-zero if more than this fraction of clips is unusable")
    ap.add_argument("--resume", action="store_true", help="continue from <models>/last.pt if present")
    a = ap.parse_args(argv)
    random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(1)
    cache, models = Path(a.cache), Path(a.models); models.mkdir(parents=True, exist_ok=True)
    clips = dataset.load_clips(a.root, a.include_tags, target=a.target)
    dataset.guard_path(models, clips)
    if not clips:
        print(f"ERROR: no approved clips found under {Path(a.root) / 'dataset'}; nothing to train on.", flush=True)
        return 2
    st = BatchStats("train_adapter", a.max_fail_frac)
    tr = load_split([c for c in clips if c.get("split") == "train"], cache, a.use_aug, st)
    va = load_split([c for c in clips if c.get("split") == "val"], cache, False, st)
    st.good(len(tr) + len(va))
    if not tr or not va:
        print(f"ERROR: need cached features for train ({len(tr)}) and val ({len(va)}) clips; run extract_features.py "
              "(and make sure the labeller put some clips in each split).", flush=True)
        st.finish()
        return 2
    n_skip = len(st.skipped)
    if n_skip:
        print(f"note: {n_skip} sample(s) excluded from training (see [skip] lines above)", flush=True)
    if st.exit_code():
        st.finish(); return 1
    print(f"train {len(tr)} clips ({sum(i['kind']=='silent' for i in tr)} silent), val {len(va)}", flush=True)
    lm = WordLM.build([i["text"] for i in tr], load_hotwords())
    model = Adapter(hidden=a.hidden)
    print("params:", sum(p.numel() for p in model.parameters()))
    bs = max(1, min(a.bs, len(tr)))
    steps_per_epoch = math.ceil(len(tr) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_epoch)
    ctc = torch.nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    best, ts, name, start_ep = 9e9, stamp(), None, 1
    last = models / "last.pt"
    if a.resume and last.exists():
        try:
            ck = torch.load(last, map_location="cpu", weights_only=False)
            if ck["cfg"] == model.cfg and ck["epochs"] == a.epochs and ck["epoch"] < a.epochs:
                model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
                best, ts, name, start_ep = ck["best"], ck["ts"], ck["name"], ck["epoch"] + 1
                print(f"resumed from epoch {ck['epoch']}", flush=True)
            else:
                print("resume skipped: last.pt does not match these settings (starting fresh)", flush=True)
        except Exception as e:
            print(f"resume skipped: last.pt unreadable ({type(e).__name__}); starting fresh", flush=True)
    bad_streak = bad_total = clipped_total = 0
    for ep in range(start_ep, a.epochs + 1):
        model.train(); random.shuffle(tr); tot = 0.0; n_ok = 0
        for i in range(0, len(tr), bs):
            batch = tr[i:i + bs]
            X, lens, ys, w = batchify(batch, True, a.silent_weight)
            loss, status = train_step(model, opt, ctc, X, lens, ys, w)
            sched.step()                      # keep the one-cycle schedule aligned even when a batch is skipped
            if status != "ok":
                bad_streak += 1; bad_total += 1
                print(f"[warn] ep {ep}: {status} on batch {i // bs} ({[it['c'].get('clip_id') for it in batch][:3]}...); batch skipped", flush=True)
                if bad_streak >= a.max_bad_batches:
                    print(f"ERROR: aborting: {bad_streak} consecutive batches had NaN/Inf loss or gradients. "
                          "Likely corrupt features or a learning rate that is too high (try --lr 3e-4). "
                          "The last valid checkpoint (if any) is untouched.", flush=True)
                    return 1
                continue
            bad_streak = 0; tot += loss * len(ys); n_ok += len(ys)
        if n_ok == 0:
            print(f"ERROR: epoch {ep}: every batch failed (NaN/Inf).", flush=True); return 1
        if not weights_finite(model):
            print(f"ERROR: model weights became non-finite in epoch {ep}; not saving. Retrain with a lower --lr.", flush=True)
            return 1
        acc = evaluate(model, va)
        # selection: silent CER when val has silent clips (the real use mode), else overall CER
        sel = acc["silent"].cer if acc["silent"].n else acc["all"].cer
        print(f"ep {ep:3d} loss {tot/max(n_ok,1):.3f} | val all {acc['all']} | spoken {acc['spoken']} | silent {acc['silent']} | {100*ep//a.epochs}%", flush=True)
        if sel < best and math.isfinite(sel):
            best = sel
            name = f"adapter-{ts}.pt"
            val = {k: dict(wer=v.wer, cer=v.cer, n=v.n) for k, v in acc.items()}
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            payload = dict(state=sd, cfg=model.cfg, vocab=VOCAB, lm=lm.to_dict(), epoch=ep,
                           tags=a.include_tags, silent_weight=a.silent_weight, val=val)
            atomic_save(models / name, lambda f: torch.save(payload, f))
            atomic_json(models / "latest.json", dict(checkpoint=name, epoch=ep, tags=a.include_tags, val=val))
        atomic_save(last, lambda f: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                                     cfg=model.cfg, epochs=a.epochs, epoch=ep, best=best, ts=ts, name=name), f))
    if name is None:
        print("ERROR: no valid checkpoint was produced (validation metric never finite).", flush=True); return 1
    print("best selection CER", f"{best*100:.1f}%", "->", name)
    try: last.unlink()          # finished: nothing to resume
    except OSError: pass
    if bad_total:
        print(f"note: {bad_total} batch(es) skipped for NaN/Inf", flush=True)
    if "local-only" in a.include_tags:
        print("NOTE: trained with local-only data; the checkpoint embeds training text (word LM). Keep it local.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
