"""Zero-shot WER on held-out clips as a function of the mouth-crop scale (and a vertical shift)."""
import json, sys, numpy as np, torch
from pathlib import Path
import dataset, mouth, train_residual as T
from common import TOKENS, DATA_ROOT, ErrAcc, norm_text
from encoder import Encoder, resample
torch.set_num_threads(8)
tokens = json.loads(Path(TOKENS).read_text(encoding="utf-8")); tokens = tokens if isinstance(tokens, list) else [tokens[str(i)] for i in range(len(tokens))]
clips = [c for c in dataset.load_clips(str(DATA_ROOT)) if c["split"] in ("val", "test")]
W, b = T.load_head(); zs = T.Residual(W, b).eval(); enc = Encoder(threads=4)
scales = [float(s) for s in sys.argv[1:]] or [0.8, 1.0, 1.2, 1.4]
for sc in scales:
    acc = ErrAcc()
    for c in clips:
        crops, valid, fps = mouth.crop_video(c["path"], 96, sc, return_valid=True, return_fps=True, smooth_window=int(__import__("os").environ.get("SM", "9")))
        import os, cv2
        post = os.environ.get("POST", "")
        if post == "clahe":
            cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)); crops = np.stack([cl.apply(f) for f in crops])
        elif post == "norm":     # per-clip contrast stretch to a fixed mean/std
            f = crops.astype(np.float32); f = (f - f.mean()) / (f.std() + 1e-3) * 50 + 110; crops = np.clip(f, 0, 255).astype(np.uint8)
        elif post == "frame":    # per-frame normalisation
            f = crops.astype(np.float32); m = f.mean((1, 2), keepdims=True); sd = f.std((1, 2), keepdims=True) + 1e-3; crops = np.clip((f - m) / sd * 50 + 110, 0, 255).astype(np.uint8)
        x = resample(crops, fps)
        if len(x) < 8: continue
        f = torch.from_numpy(enc.encode(x).astype(np.float32))
        with torch.no_grad(): lp = zs(f[None])[0]
        acc.add(norm_text(c["text"]), T.greedy(lp, tokens))
    print(f"scale {sc}: zero-shot {acc}", flush=True)
