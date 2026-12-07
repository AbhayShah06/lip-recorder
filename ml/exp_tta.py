"""Test-time augmentation: average the adapter's probabilities over several crop offsets (same frame alignment)."""
import json, sys, os, time, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live"))
import dataset, ctc_lm, train_residual as T, model as LM
from common import TOKENS, CACHE, DATA_ROOT, norm_text, wer_counts, load_feat
from encoder import Encoder
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
P = str(DATA_ROOT); torch.set_num_threads(8); enc = Encoder(threads=8)
ptr = json.load(open(DATA_ROOT / "models" / "residual.json", encoding="utf-8-sig")); ck = torch.load(DATA_ROOT / "models" / ptr["checkpoint"], map_location="cpu", weights_only=False)
def one(st): r = T.Residual(torch.zeros(5049, 768), torch.zeros(5049)); r.load_state_dict(st); return r.eval()
m = T.Ens([one(s) for s in ck["states"]]).eval()
evc = [c for c in dataset.load_clips(P) if c["split"] in ("val", "test")]
OFFS = {1: [(4, 4)], 3: [(4, 4), (2, 4), (6, 4)], 5: [(4, 4), (2, 4), (6, 4), (4, 2), (4, 6)], 9: [(4, 4), (2, 4), (6, 4), (4, 2), (4, 6), (2, 2), (6, 6), (2, 6), (6, 2)]}
nW = sum(wer_counts(c["text"], "")[1] for c in evc); res = {k: 0 for k in OFFS}; t_enc = {k: 0.0 for k in OFFS}
for c in evc:
    cz = np.load(Path(CACHE) / "crops" / f"{c['clip_id']}.npz")["crops"]
    if len(cz) < 8: continue
    L = []
    for off in OFFS[9]:
        t0 = time.time(); f = torch.from_numpy(enc.encode(cz, off=off).astype(np.float32)); 
        with torch.no_grad(): L.append(m(f[None])[0])
    for k, offs in OFFS.items():
        idx = [OFFS[9].index(o) for o in offs]
        lp = torch.logsumexp(torch.stack([L[i] for i in idx]), 0) - np.log(len(idx))
        res[k] += wer_counts(c["text"], T.greedy(lp, tokens))[0]
for k in OFFS: print(f"TTA {k} offsets: greedy WER {100 * res[k] / nW:.1f}", flush=True)
