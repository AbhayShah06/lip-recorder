"""Model selection for the live engine.

  personal  ml.recognizer.Recognizer on the profile's trained adapter (beam search + word LM).
  preview   the pretrained encoder's zero-shot greedy CTC decode. Rough: accuracy is low until the
            user trains. Always reported as mode "preview" so the UI can say so.
  none      neither can run: load() raises ModelError(message, fix). Nothing is ever faked.

DemoRecognizer (canned text) exists ONLY behind `--demo` for tests; it is never reachable from the
production path.
"""
import importlib.util
import logging
import os
import sys
import time

import cv2
import numpy as np

from config import ROOT

log = logging.getLogger("model")
ML_DIR = os.path.join(ROOT, "ml")
if ML_DIR not in sys.path:          # ml/ modules import each other as top-level names
    sys.path.insert(0, ML_DIR)

FACE_FIX = ("The face model file is missing. Reinstall Lip Recorder, or follow ml/README.md "
            "(download face_landmarker.task into ml/models/pretrained).")


class ModelError(RuntimeError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.message, self.fix = message, fix


class NoFace(RuntimeError):
    """The mouth could not be located in enough frames of a phrase."""


class Loaded:
    def __init__(self, mode, decode, crop, detail=""):
        self.mode, self.decode, self.crop, self.detail = mode, decode, crop, detail


# ---------------------------------------------------------------- crops
def mouth_crop(frames, fps=30.0):
    """BGR frames -> uint8 [T,96,96] via MediaPipe. Raises NoFace if the face is mostly not found."""
    from mouth import crop_mouth_frames
    out, valid = crop_mouth_frames(frames, fps=fps, return_valid=True)
    if len(valid) == 0 or float(valid.mean()) < 0.5:
        raise NoFace("face not visible")
    return out


def simple_crop(frames, fps=30.0):
    """Fixed lower-face centre crop. TEST ONLY (stubs/demo): not used with real models."""
    out = []
    for f in frames:
        h, w = f.shape[:2]
        c = f[int(h * 0.5):int(h * 0.88), int(w * 0.28):int(w * 0.72)]
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        out.append(cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA))
    return np.stack(out).astype(np.uint8)


# ---------------------------------------------------------------- test-only recognisers
class DemoRecognizer:
    """Canned output for tests (`--demo`)."""

    def decode(self, mouth_frames, fps):
        time.sleep(0.05)
        return {"text": "this is a demo phrase", "confidence": 0.9}


def load_stub(path):
    """`--stub-model file.py`: a module exposing decode(mouth, fps) -> dict. Test only."""
    spec = importlib.util.spec_from_file_location("lip_stub_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return Loaded("personal", mod.decode, getattr(mod, "crop", simple_crop), "stub model (test)")


# ---------------------------------------------------------------- real models
def _greedy_confidence(logp, encoder):
    """Mean probability of the frames that emitted a token (rough, not calibrated)."""
    ids = logp.argmax(-1)
    eos = len(encoder.tokens) - 1
    keep = (ids != 0) & (ids != eos)
    if not keep.any():
        return 0.0
    return float(np.exp(logp.max(-1)[keep]).mean())


def _load_preview(model_dir_note=""):
    try:
        from common import ModelNotReady, MIN_FRAMES
        from encoder import Encoder, resample
    except Exception as e:
        raise ModelError("The lip-reading tools could not be loaded (%s)." % type(e).__name__,
                         "Run the app from a full install, or set up ml/.venv (see ml/README.md).")
    try:
        enc = Encoder()
    except ModelNotReady as e:
        raise ModelError(str(e), "Open the Model tab to see what is missing, or run `python ml/doctor.py`.")
    except Exception as e:
        raise ModelError("The general lip-reading model could not start (%s: %s)." % (type(e).__name__, str(e)[:120]),
                         "Run `python ml/doctor.py` to check the installation.")

    def decode(mouth, fps):
        x = resample(np.asarray(mouth).astype(np.uint8), fps)
        if len(x) < MIN_FRAMES:
            return {"text": "", "confidence": 0.0}
        _, lp = enc.encode(x, want_logp=True)
        return {"text": enc.greedy_text(lp), "confidence": _greedy_confidence(lp, enc)}

    return decode


LM_PARAMS = dict(alpha=0.45, beta=1.75, beam=12)        # tuned by ml/eval_lm.py
LM_KW = dict(hot_boost=1.0, oov=-11.0, text_weight=1.0)


def lm_enabled(profile_dir=None, env=None):
    """True when LIP_LM=1 or the profile's live.json has "lm_rescoring": true (opt-in)."""
    env = os.environ if env is None else env
    if env.get("LIP_LM") in ("1", "true", "yes"):
        return True
    if env.get("LIP_LM") in ("0", "false", "no"):
        return False
    if not profile_dir:
        return False
    try:
        import config
        return bool(config.load_live(profile_dir, create=False).get("lm_rescoring"))
    except Exception:
        return False


def build_profile_lm(profile_dir):
    """WordLM from the profile's approved clip texts + ml/everyday_phrases.txt + hotwords.txt."""
    import ctc_lm
    from common import norm_text
    texts = []
    try:
        import dataset
        texts = [norm_text(c["text"]) for c in dataset.load_clips(profile_dir) if c.get("text")]
    except Exception:
        log.exception("lm: could not read clip texts")
    hot = ctc_lm.load_corpus(os.path.join(profile_dir, "hotwords.txt")) if profile_dir else []
    phrases = ctc_lm.load_corpus(os.path.join(ML_DIR, "everyday_phrases.txt"))
    try:    # shared vocabulary packs (cities, countries, brands): identical for every user, no personal data
        phrases = phrases + ctc_lm.load_packs(os.path.join(ML_DIR, "vocab", "packs"))
    except Exception:
        log.exception("lm: could not read vocabulary packs")
    try:    # the user's own practice sentences (Train queue) also teach the language model how they talk
        pp = os.path.join(profile_dir, "personal-phrases.txt") if profile_dir else ""
        if pp and os.path.exists(pp):
            lines = [norm_text(l) for l in open(pp, encoding="utf-8-sig").read().splitlines() if l.strip() and not l.startswith("#")]
            phrases = phrases + [l for l in lines if l]
    except Exception:
        log.exception("lm: could not read personal phrases")
    return ctc_lm.WordLM(texts, hot, extra=phrases, **LM_KW)


def build_bank(profile_dir, encfn):
    """Phrase bank for snapping: approved clip texts + the profile's personal-phrases.txt."""
    import ctc_lm
    from common import norm_text
    phr = []
    try:
        import dataset
        phr += [norm_text(c["text"]) for c in dataset.load_clips(profile_dir) if c.get("text")]
    except Exception:
        log.exception("bank: could not read clip texts")
    try:
        pp = os.path.join(profile_dir, "personal-phrases.txt")
        if os.path.exists(pp):
            import re
            for l in open(pp, encoding="utf-8-sig").read().splitlines():
                if not l.strip() or l.startswith("#"): continue
                phr.append(norm_text(l))
                # short phrases are said on their own too: "Can you hear me now? My laptop..." also gives "can you hear me now"
                for x in re.split(r"[.?!;,]+", l):
                    x = norm_text(x)
                    if len(x.split()) >= 2 and x != phr[-1]: phr.append(x)
    except Exception:
        log.exception("bank: could not read personal phrases")
    return ctc_lm.PhraseBank(phr, encfn)


def _load_residual(mdir, lm=None, bank=None, snap_margin=None):
    """Pretrained encoder + the personal residual adapter/head (ml/train_residual.py), greedy CTC."""
    import json
    import torch
    from common import ModelNotReady, MIN_FRAMES
    from encoder import Encoder, resample
    from train_residual import Residual, greedy
    ptr = json.load(open(os.path.join(mdir, "residual.json"), encoding="utf-8-sig"))
    ck = torch.load(os.path.join(mdir, ptr["checkpoint"]), map_location="cpu", weights_only=False)
    torch.set_num_threads(2)
    def _one(st):
        r = Residual(torch.zeros(5049, 768), torch.zeros(5049)); r.load_state_dict(st); return r.eval()
    if ck.get("states"):    # ensemble: average the models' probabilities
        from train_residual import Ens
        m = Ens([_one(st) for st in ck["states"]]).eval()
    else:
        m = _one(ck["state"])
    enc = Encoder(threads=2)
    _tta = int(os.environ.get("LIP_TTA", "3") or 3)

    def decode(mouth, fps):
        x = resample(np.asarray(mouth).astype(np.uint8), fps)
        if len(x) < MIN_FRAMES:
            return {"text": "", "confidence": 0.0}
        # test-time augmentation: average the model's probabilities over a few crop offsets (about +1 point; ml/exp_tta.py)
        offs = [None] if _tta <= 1 else [(4, 4), (2, 4), (6, 4)][:_tta]
        with torch.no_grad():
            L = [m(torch.from_numpy(enc.encode(x, off=o))[None])[0] for o in offs]
            lp = L[0] if len(L) == 1 else torch.logsumexp(torch.stack(L), 0) - float(np.log(len(L)))
        ids = lp.argmax(-1); keep = (ids != 0) & (ids != len(enc.tokens) - 1)
        conf = float(lp.max(-1).values.exp()[keep].mean()) if bool(keep.any()) else 0.0
        text = greedy(lp, enc.tokens)
        if lm is not None:
            try:
                import ctc_lm
                text = ctc_lm.decode(lp.numpy(), enc.tokens, lm, **LM_PARAMS) or text
            except Exception:
                log.exception("lm decode failed; using greedy")
        if bank is not None and text:
            try:
                hit = bank.snap(lp.numpy(), text, snap_margin)
                if hit:
                    log.info("snapped to a practised phrase")
                    text = hit
            except Exception:
                log.exception("snap failed")
        return {"text": text, "confidence": conf}
    return decode


def load(profile_dir=None, model_dir=None, demo=False, stub=None):
    """Return Loaded. Raises ModelError when no model can run."""
    if stub:
        return load_stub(stub)
    if demo:
        return Loaded("personal", DemoRecognizer().decode, simple_crop, "demo recogniser (test only)")
    try:
        from common import FACE_TASK
    except Exception:
        FACE_TASK = None
    if FACE_TASK is not None and not os.path.exists(FACE_TASK):
        raise ModelError("The face-tracking model file is missing.", FACE_FIX)
    try:
        import mediapipe  # noqa: F401
    except Exception:
        raise ModelError("Face tracking (mediapipe) is not installed.",
                         "Install the model tools: ml/.venv/Scripts/pip install -r ml/requirements.txt.")
    mdir = model_dir or (os.path.join(profile_dir, "models") if profile_dir else None)
    warn = ""
    if mdir and os.path.exists(os.path.join(mdir, "residual.json")):
        try:
            pdir = profile_dir or os.path.dirname(os.path.abspath(mdir))
            lm = None
            if lm_enabled(pdir):
                try:
                    lm = build_profile_lm(pdir)
                except Exception:
                    log.exception("lm unavailable; using greedy")
            bank, margin = None, None
            try:
                import config as _cfg
                margin = float(os.environ.get("LIP_SNAP_MARGIN") or _cfg.load_live(pdir, create=False).get("snap_margin", 2.5))
                if margin > -9:
                    import json as _j
                    from common import TOKENS
                    from train_residual import make_tok
                    tk = _j.load(open(TOKENS, encoding="utf-8"))
                    tk = tk if isinstance(tk, list) else [tk[str(i)] for i in range(len(tk))]
                    bank = build_bank(pdir, make_tok(tk))
            except Exception:
                log.exception("phrase bank unavailable")
                bank = None
            return Loaded("personal", _load_residual(mdir, lm, bank, margin), mouth_crop,
                          "your trained model" + (" + language model" if lm else "") + (" + phrase snap" if bank else ""))
        except MemoryError:
            raise
        except Exception as e:
            warn = "Your trained model failed to load (%s: %s)." % (type(e).__name__, str(e)[:100])
            log.exception("residual model failed")
    if mdir and os.path.exists(os.path.join(mdir, "latest.json")):
        try:
            from common import ModelNotReady
            from recognizer import Recognizer
            rec = Recognizer(model_dir=mdir)
            return Loaded("personal", rec.decode, mouth_crop, "personal model")
        except ModelNotReady as e:
            warn = "Your trained model could not be used: %s" % e
            log.warning("personal model unusable: %s", e)
        except MemoryError:
            raise
        except Exception as e:
            warn = "Your trained model failed to load (%s)." % type(e).__name__
            log.exception("personal model failed")
    dec = _load_preview()
    return Loaded("preview", dec, mouth_crop, warn or "no trained model yet")
