"""Experiments: what can post-processing (LM / phrase snap / LLM) add on top of the lip model? Held-out val+test clips only.
Candidates are scored by pooled WER. 'oracle' = best candidate in the n-best list (the ceiling for any re-ranker)."""
import json, sys, pickle, time
from pathlib import Path
import numpy as np, torch
import dataset, ctc_lm
from common import CACHE, MODELS, TOKENS, DATA_ROOT, norm_text, wer_counts
from train_residual import Residual
PH = Path(__file__).with_name("everyday_phrases.txt")
torch.set_num_threads(3)
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
clips = dataset.load_clips(str(DATA_ROOT))
ptr = json.loads((MODELS / "residual.json").read_text(encoding="utf-8-sig"))
ck = torch.load(MODELS / ptr["checkpoint"], map_location="cpu", weights_only=False)
m = Residual(torch.zeros(5049, 768), torch.zeros(5049)); m.load_state_dict(ck["state"]); m.eval()
pool, train_texts = [], []
for c in clips:
    if c["split"] == "train": train_texts.append(norm_text(c["text"])); continue
    if c["split"] not in ("val", "test"): continue
    f = CACHE / f"{c['clip_id']}.npy"
    if not f.exists(): continue
    with torch.no_grad(): lp = m(torch.from_numpy(np.load(f, allow_pickle=False).astype(np.float32))[None])[0].numpy()
    pool.append(dict(id=c["clip_id"], ref=norm_text(c["text"]), lp=lp, kind=c.get("kind")))
pool_texts = {p["ref"] for p in pool}
hot = [h.strip() for h in (DATA_ROOT / "hotwords.txt").read_text(encoding="utf-8-sig").splitlines() if h.strip()]
phr = [t for t in ctc_lm.load_corpus(str(PH)) if t not in pool_texts]
pers = [t for t in ctc_lm.load_corpus(str(DATA_ROOT / "personal-phrases.txt")) if t not in pool_texts]
lm = ctc_lm.WordLM(train_texts, hot, extra=phr + pers, text_weight=2.0)
ALPHA, BETA = 0.7, 1.5
def W(refs, hyps):
    e = sum(wer_counts(r, h)[0] for r, h in zip(refs, hyps)); n = sum(wer_counts(r, h)[1] for r, h in zip(refs, hyps)); return 100 * e / n
refs = [p["ref"] for p in pool]
t0 = time.time()
for p in pool: p["nb"] = ctc_lm.decode(p["lp"], tokens, lm, alpha=ALPHA, beta=BETA, beam=24, nbest=True)
print(f"pooled {len(pool)} clips, train texts {len(train_texts)}, n-best decode {time.time()-t0:.0f}s, mean n-best size {np.mean([len(p['nb']) for p in pool]):.1f}", flush=True)
print(f"LM beam top-1      WER {W(refs, [p['nb'][0][0] for p in pool]):.1f}%")
orc = []
for p in pool: orc.append(min((h[0] for h in p["nb"]), key=lambda h: wer_counts(p["ref"], h)[0]))
print(f"n-best ORACLE      WER {W(refs, orc):.1f}%   <- ceiling for ANY re-ranker (LLM included) on these candidates")
pickle.dump(pool, open("exp_pool.pkl", "wb"))
