"""Frozen pretrained Auto-AVSR VSR encoder (ONNX int8) -> 768-d features + SentencePiece CTC log-probs."""
import json
import numpy as np
from common import ENC_FEAT, ENC_RAW, TOKENS, ENC_FPS, CROP, FEAT_DIM, ModelNotReady, MIN_FRAMES

MAX_T = 500  # position table was trimmed to 500 frames (20 s @ 25 fps)


def resample(crops, src_fps, dst_fps=ENC_FPS):
    """Nearest-frame resample [T,H,W] from src_fps to dst_fps."""
    if len(crops) == 0 or abs(src_fps - dst_fps) < 0.5:
        return crops
    if not (src_fps == src_fps and 1.0 <= src_fps <= 1000.0):   # NaN / 0 / absurd fps from a broken container
        src_fps = 30.0
    n = max(1, int(round(len(crops) * dst_fps / src_fps)))
    return crops[np.minimum((np.arange(n) * src_fps / dst_fps).astype(int), len(crops) - 1)]


def center_crop(crops, off=None):
    H, W = crops.shape[1:3]
    if H < CROP or W < CROP:
        raise ValueError(f"crops must be >= {CROP}px, got {H}x{W}")
    y = (H - CROP) // 2 if off is None else off[0]
    x = (W - CROP) // 2 if off is None else off[1]
    return crops[:, y:y + CROP, x:x + CROP]


class Encoder:
    def __init__(self, providers=None, threads=0):
        import onnxruntime as ort
        if not ENC_FEAT.exists() or ENC_FEAT.stat().st_size == 0:
            if not ENC_RAW.exists() or ENC_RAW.stat().st_size == 0:
                raise ModelNotReady(f"Pretrained encoder missing: {ENC_RAW} not found. Fix: run "
                                    "`python ml/export_onnx.py --download` (203 MB), then `python ml/doctor.py`.")
            from export_onnx import patch
            try:
                patch()
            except Exception as e:
                raise ModelNotReady(f"Could not build {ENC_FEAT.name} from {ENC_RAW.name} ({type(e).__name__}: {e}). "
                                    f"The download is probably truncated: delete {ENC_RAW.name} and re-run "
                                    "`python ml/export_onnx.py --download`.")
        if not TOKENS.exists():
            raise ModelNotReady(f"Vocabulary file missing: {TOKENS}. Fix: `python ml/export_onnx.py --download`.")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        try:
            self.sess = ort.InferenceSession(str(ENC_FEAT), so, providers=providers or ["CPUExecutionProvider"])
        except Exception as e:
            raise ModelNotReady(f"Encoder {ENC_FEAT.name} failed to load in ONNX Runtime ({type(e).__name__}: {str(e)[:200]}). "
                                f"Likely a truncated/corrupt file or an onnxruntime version/provider problem. Fix: delete {ENC_FEAT.name} "
                                f"(it is rebuilt from {ENC_RAW.name}) and run `python ml/doctor.py`.")
        try:
            toks = json.loads(TOKENS.read_text(encoding="utf-8"))
        except Exception as e:
            raise ModelNotReady(f"{TOKENS.name} is not valid JSON ({e}). Fix: delete it and run `python ml/export_onnx.py --download`.")
        self.tokens = toks if isinstance(toks, list) else [toks[str(i)] for i in range(len(toks))]

    def _run(self, crops88):
        x = (crops88.astype(np.float32) / 255.0 - 0.421) / 0.165
        return self.sess.run(["features", "log_probs"], {"video": x[None, None]})

    def encode(self, crops, off=None, want_logp=False):
        """crops uint8 [T,>=88,>=88] at 25 fps -> feats float32 [T,768] (and log_probs [T,5049])."""
        c = center_crop(crops, off)
        if len(c) < MIN_FRAMES:
            raise ValueError(f"clip too short for the encoder: {len(c)} frames (< {MIN_FRAMES})")
        n_chunks = -(-len(c) // MAX_T)           # equal-sized chunks: no tiny tail, none above MAX_T
        size = -(-len(c) // n_chunks)
        F, L = [], []
        for s in range(0, len(c), size):
            f, lp = self._run(c[s:s + size])
            F.append(f[0]); L.append(lp)
        feats = np.concatenate(F) if F else np.zeros((0, FEAT_DIM), np.float32)
        if feats.shape[-1] != FEAT_DIM or not np.isfinite(feats).all():
            raise RuntimeError(f"encoder produced invalid features (shape {feats.shape}, finite={bool(np.isfinite(feats).all())})")
        if want_logp:
            return feats, (np.concatenate(L) if L else None)
        return feats

    def greedy_text(self, logp):
        """Zero-shot greedy CTC decode of the pretrained SentencePiece head -> lowercase text."""
        ids = logp.argmax(-1)
        out, prev = [], -1
        eos = len(self.tokens) - 1
        for i in ids:
            if i != prev and i != 0 and i != eos:
                out.append(self.tokens[i])
            prev = i
        return "".join(out).replace("\u2581", " ").strip().lower()
