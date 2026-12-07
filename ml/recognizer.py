"""Inference interface for the live app.

    r = Recognizer()                      # raises ModelNotReady if nothing trained yet
    r.decode(mouth_frames, fps) -> {"text", "confidence", "words": [{"word","start","end","conf"}]}
mouth_frames: uint8 [T,H,W] grayscale crops (H,W >= 88; 96 from mouth.py is ideal). start/end are seconds.
"""
import json
from pathlib import Path
import numpy as np
import torch
from common import ML, MODELS, ENC_FPS, VOCAB, ModelNotReady, MIN_FRAMES
from encoder import Encoder, resample
from adapter import Adapter
from lm import WordLM, load_hotwords, beam_decode


def load_checkpoint(d):
    """Load + validate the adapter checkpoint named by d/latest.json. Raises ModelNotReady saying exactly what is wrong."""
    d = Path(d)
    lj = d / "latest.json"
    if not lj.exists():
        raise ModelNotReady(f"No trained model yet: {lj} does not exist. Step missing: train the adapter "
                            "(record + label clips, then run_pipeline / train_adapter.py).")
    try:
        ptr = json.loads(lj.read_text(encoding="utf-8-sig"))
        name = ptr["checkpoint"]
    except Exception as e:
        raise ModelNotReady(f"{lj} is unreadable or has no 'checkpoint' entry ({type(e).__name__}: {e}). "
                            "Re-run train_adapter.py to rewrite it.")
    f = d / name
    if not f.exists():
        raise ModelNotReady(f"{lj.name} points to {name} but {f} is missing (deleted or moved). "
                            "Restore it from a backup or re-run train_adapter.py.")
    if f.stat().st_size == 0:
        raise ModelNotReady(f"Checkpoint {f} is empty (0 bytes; an interrupted save). Re-run train_adapter.py.")
    try:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        for k in ("state", "cfg", "lm"):
            if k not in ck:
                raise KeyError(k)
    except Exception as e:
        raise ModelNotReady(f"Checkpoint {f.name} cannot be loaded ({type(e).__name__}: {str(e)[:150]}); it is "
                            "corrupt or from another version. Re-run train_adapter.py.")
    if list(ck.get("vocab", VOCAB)) != list(VOCAB):
        raise ModelNotReady(f"Checkpoint {f.name} was trained with a different character vocabulary "
                            f"({len(ck.get('vocab', []))} symbols) than this code ({len(VOCAB)}). Retrain with train_adapter.py.")
    bad = [k for k, v in ck["state"].items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]
    if bad:
        raise ModelNotReady(f"Checkpoint {f.name} has NaN/Inf weights ({bad[0]}...). Retrain; the previous best is not usable.")
    return ptr, ck


class Recognizer:
    def __init__(self, model_dir=None, providers=None, beam=24, alpha=0.5, beta=1.0, hot_boost=0.8):
        d = Path(model_dir) if model_dir else MODELS
        ptr, ck = load_checkpoint(d)
        try:
            self.model = Adapter(**ck["cfg"]); self.model.load_state_dict(ck["state"]); self.model.eval()
        except Exception as e:
            raise ModelNotReady(f"Checkpoint {ptr['checkpoint']} does not match this code's Adapter architecture "
                                f"(cfg {ck.get('cfg')}; {type(e).__name__}: {str(e)[:150]}). Retrain with train_adapter.py.")
        self.lm = WordLM.from_dict(ck["lm"], hotwords=load_hotwords())   # profile hotwords.txt (LIP_PROFILE_DIR) edits apply without retraining
        self.encoder = Encoder(providers=providers)       # raises ModelNotReady if pretrained ONNX missing
        self.kw = dict(beam=beam, alpha=alpha, beta=beta, hot_boost=hot_boost)
        self.info = ptr

    def decode(self, mouth_frames: np.ndarray, fps: float) -> dict:
        x = np.asarray(mouth_frames)
        if x.ndim == 4:
            x = x[..., 0]
        x = resample(x.astype(np.uint8), fps)
        if len(x) < MIN_FRAMES:
            return {"text": "", "confidence": 0.0, "words": []}
        feats = self.encoder.encode(x)
        if len(feats) < 1:
            return {"text": "", "confidence": 0.0, "words": []}
        with torch.no_grad():
            lp, _ = self.model(torch.from_numpy(feats)[None], torch.tensor([len(feats)]))
        r = beam_decode(lp[0].numpy(), self.lm, **self.kw)
        sec = 1.0 / (2 * ENC_FPS)     # adapter output is 50 fps
        for w in r["words"]:
            w["start"], w["end"] = round(w["start"] * sec, 3), round((w["end"] + 1) * sec, 3)
        return {"text": r["text"], "confidence": r["confidence"], "words": r["words"]}
