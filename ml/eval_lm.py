"""Leak-free evaluation of CTC LM rescoring on the pooled val+test clips.

  LIP_PROFILE_DIR=<profile> python eval_lm.py [--grid coarse|fine] [--workers 2]

The LM corpus is train-clip texts + ml/everyday_phrases.txt + hotwords. Pooled (val+test) clip texts are never
used, so the same LM serves every fold; hyper-parameters are chosen on the other folds only (nested selection).
"""
import argparse, itertools, json, random, sys, time
from pathlib import Path
import numpy as np, torch
import dataset, ctc_lm
from common import CACHE, MODELS, TOKENS, DATA_ROOT, norm_text, wer_counts, cer_counts
from train_residual import Residual, make_tok, greedy

PHRASES = Path(__file__).with_name("everyday_phrases.txt")

def build_lm(train_texts, hotwords, phrases, **kw):
    return ctc_lm.WordLM(train_texts, hotwords, extra=phrases, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="coarse"); ap.add_argument("--beam", type=int, default=12)
    ap.add_argument("--no-phrases", action="store_true"); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cache", default=None, help="pickle with pooled log-probs (speeds up reruns)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
    enc = make_tok(tokens)
    clips = dataset.load_clips(str(DATA_ROOT))
    ptr = json.loads((MODELS / "residual.json").read_text(encoding="utf-8-sig"))
    ck = torch.load(MODELS / ptr["checkpoint"], map_location="cpu", weights_only=False)
    m = Residual(torch.zeros(5049, 768), torch.zeros(5049)); m.load_state_dict(ck["state"]); m.eval()
    pool, train_texts = [], []
    for c in clips:
        if c["split"] == "train":
            train_texts.append(norm_text(c["text"]))
        elif c["split"] in ("val", "test"):
            f = CACHE / f"{c['clip_id']}.npy"
            if not f.exists(): continue
            x = np.load(f, allow_pickle=False).astype(np.float32)
            with torch.no_grad(): lp = m(torch.from_numpy(x)[None])[0].numpy()
            pool.append(dict(id=c["clip_id"], split=c["split"], ref=norm_text(c["text"]), lp=lp))
    pool_texts = {p["ref"] for p in pool}
    overlap = sum(t in pool_texts for t in train_texts)
    hot = [h.strip() for h in (DATA_ROOT / "hotwords.txt").read_text(encoding="utf-8-sig").splitlines() if h.strip()]
    phrases = [] if a.no_phrases else ctc_lm.load_corpus(str(PHRASES))
    leak = sum(t in pool_texts for t in phrases); phrases = [t for t in phrases if t not in pool_texts]
    print(f"pooled={len(pool)} train_texts={len(train_texts)} phrases={len(phrases)} hot={len(hot)} "
          f"train-text/pool exact overlap={overlap} phrase/pool overlap={leak}", flush=True)
    for p in pool:
        p["greedy"] = greedy(torch.from_numpy(p["lp"]), tokens)
    g = [wer_counts(p["ref"], p["greedy"]) for p in pool]; gc = [cer_counts(p["ref"], p["greedy"]) for p in pool]
    print(f"greedy pooled WER={sum(e for e, _ in g)/sum(n for _, n in g)*100:.1f}% CER={sum(e for e, _ in gc)/sum(n for _, n in gc)*100:.1f}%", flush=True)

    if a.grid == "fine":
        space = dict(alpha=[0.4, 0.7, 1.0, 1.4], beta=[0.5, 1.5, 2.5, 3.5], hot=[0.0, 1.0, 2.0], oov=[-8.0, -11.0], tw=[1.0, 3.0])
    else:
        space = dict(alpha=[0.5, 1.0], beta=[1.0, 2.5], hot=[1.0], oov=[-9.0], tw=[2.0])
    keys = list(space); cfgs = [dict(zip(keys, v)) for v in itertools.product(*space.values())]
    lms = {}
    res = {}                                           # cfg tuple -> per-clip (we, wn, ce, cn)
    t0 = time.time()
    for ci, cfg in enumerate(cfgs):
        k = (cfg["hot"], cfg["oov"], cfg["tw"])
        if k not in lms:
            lms[k] = build_lm(train_texts, hot, phrases, hot_boost=cfg["hot"], oov=cfg["oov"], text_weight=cfg["tw"])
        lm = lms[k]; rows = []
        for p in pool:
            h = ctc_lm.decode(p["lp"], tokens, lm, alpha=cfg["alpha"], beta=cfg["beta"], beam=a.beam)
            rows.append(wer_counts(p["ref"], h) + cer_counts(p["ref"], h))
        res[tuple(cfg.values())] = rows
        W = sum(r[0] for r in rows) / sum(r[1] for r in rows)
        print(f"[{ci+1}/{len(cfgs)}] {cfg} WER={W*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
    N = len(pool); gw = sum(e for e, _ in g); gn = sum(n for _, n in g)
    tot = {k: sum(r[0] for r in v) for k, v in res.items()}
    best = min(tot, key=tot.get)
    print(f"\nbest pooled (tuned on pooled, optimistic): {dict(zip(keys, best))} WER={tot[best]/gn*100:.1f}% vs greedy {gw/gn*100:.1f}%")
    rows = res[best]; ce = sum(r[2] for r in rows); cn = sum(r[3] for r in rows)
    print(f"  CER={ce/cn*100:.1f}% vs greedy {sum(e for e,_ in gc)/sum(n for _,n in gc)*100:.1f}%")
    for sp in ("val", "test"):
        ix = [i for i, p in enumerate(pool) if p["split"] == sp]
        print(f"  {sp}: greedy {sum(g[i][0] for i in ix)/sum(g[i][1] for i in ix)*100:.1f}% -> LM {sum(rows[i][0] for i in ix)/sum(rows[i][1] for i in ix)*100:.1f}%")
    tr_set = set(train_texts); nov = [i for i, p in enumerate(pool) if p["ref"] not in tr_set]
    print(f"  novel sentences only (not in train texts, n={len(nov)}): greedy {sum(g[i][0] for i in nov)/sum(g[i][1] for i in nov)*100:.1f}% -> LM {sum(rows[i][0] for i in nov)/sum(rows[i][1] for i in nov)*100:.1f}%")
    # nested k-fold: choose config on the other folds, score on the held-out fold
    idx = list(range(N)); random.Random(0).shuffle(idx); folds = [idx[i::a.folds] for i in range(a.folds)]
    d_all = []
    for fi, f in enumerate(folds):
        rest = [i for i in idx if i not in set(f)]
        pick = min(res, key=lambda k: sum(res[k][i][0] for i in rest))
        gl = sum(g[i][0] for i in f); n = sum(g[i][1] for i in f); ll = sum(res[pick][i][0] for i in f)
        d_all.append((gl - ll) / n * 100)
        print(f"fold {fi}: n={len(f)} greedy {gl/n*100:.1f}% LM {ll/n*100:.1f}% gain {d_all[-1]:+.1f} (cfg {dict(zip(keys, pick))})")
    tl = sum(res[min(res, key=lambda k: sum(res[k][i][0] for i in idx if i not in set(f)))][i][0] for f in folds for i in f)
    print(f"nested 5-fold overall: greedy {gw/gn*100:.1f}% -> LM {tl/gn*100:.1f}% (gain {(gw-tl)/gn*100:+.1f}); folds positive {sum(d > 0 for d in d_all)}/{len(d_all)}")


if __name__ == "__main__":
    sys.exit(main())
