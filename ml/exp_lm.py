"""Tune the word-LM weights on the current ensemble, with held-out phrases REMOVED from the LM corpus (the realistic 'new phrase' case)."""
import json, sys, os, itertools, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live"))
import dataset, ctc_lm, train_residual as T, model as LM
from common import TOKENS, CACHE, DATA_ROOT, norm_text, wer_counts
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
enc = T.make_tok(tokens); torch.set_num_threads(8); P = str(DATA_ROOT)
ptr = json.load(open(DATA_ROOT / "models" / "residual.json", encoding="utf-8-sig")); ck = torch.load(DATA_ROOT / "models" / ptr["checkpoint"], map_location="cpu", weights_only=False)
def one(st): r = T.Residual(torch.zeros(5049, 768), torch.zeros(5049)); r.load_state_dict(st); return r.eval()
m = T.Ens([one(s) for s in ck["states"]]).eval()
clips = dataset.load_clips(P); trc = [c for c in clips if c["split"] == "train"]; evc = [c for c in clips if c["split"] in ("val", "test")]
ev = T.load_items(evc, CACHE, enc, 0); refs = {norm_text(c["text"]) for c in evc}
texts = [norm_text(c["text"]) for c in trc if c.get("text")]
hot = ctc_lm.load_corpus(os.path.join(P, "hotwords.txt"))
extra = ctc_lm.load_corpus(os.path.join(LM.ML_DIR, "everyday_phrases.txt")) + ctc_lm.load_packs(os.path.join(LM.ML_DIR, "vocab", "packs"))
pp = [norm_text(l) for l in open(os.path.join(P, "personal-phrases.txt"), encoding="utf-8-sig").read().splitlines() if l.strip() and not l.startswith("#")]
extra += [l for l in pp if l and l not in refs and not any(l in r or r in l for r in refs)]
lps = []
for it in ev:
    with torch.no_grad(): lps.append(m(it["x"][None])[0].numpy())
nW = sum(wer_counts(it["text"], "")[1] for it in ev)
def run(alpha, beta, oov, hb):
    kw = dict(hot_boost=hb, oov=oov, text_weight=1.0); lm = ctc_lm.WordLM(texts, hot, extra=extra, **kw)
    e = 0
    for it, lp in zip(ev, lps): e += wer_counts(it["text"], ctc_lm.decode(lp, tokens, lm, alpha=alpha, beta=beta, beam=12) or T.greedy(torch.from_numpy(lp), tokens))[0]
    return 100 * e / nW
e = sum(wer_counts(it["text"], T.greedy(torch.from_numpy(lp), tokens))[0] for it, lp in zip(ev, lps)); print("greedy %.1f" % (100 * e / nW), flush=True)
for a, b in itertools.product([0.2, 0.3, 0.4, 0.5, 0.55], [1.0, 1.5, 2.0]):
    print(f"alpha {a} beta {b}: {run(a, b, -11.0, 1.0):.1f}", flush=True)
