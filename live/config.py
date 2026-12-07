"""Configuration.

Two layers:
  * tuning     live/config.json overlaid on TUNING (camera size, ROI, VAD timings): developer knobs.
  * user       <profile>/live.json overlaid on USER_DEFAULTS: what the Live page edits.
The desktop shell (electron/live.js) is the normal writer of live.json; the engine creates it with
defaults when missing and only rewrites it when asked to persist. Writes are atomic (temp + replace).
"""
import json
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONFIG_PATH = os.path.join(HERE, "config.json")

TUNING = {
    "width": 640, "height": 480, "fps": 30, "max_store_width": 640,
    "roi": [0.28, 0.50, 0.72, 0.88],
    "start_s": 0.25, "end_s": 1.0, "min_phrase_s": 0.3, "pad_s": 0.2, "lead_pad_s": 0.5,
    "inter_key_delay_ms": 8, "keep_captures": 300,
}

USER_DEFAULTS = {
    "hotkey": "Ctrl+Alt+L",
    "typing": True,            # type the words at the cursor of the focused app (Ctrl+Alt+T pauses it)
    "min_confidence": 0.0,
    "max_delay_s": 10,
    "camera_index": 0,
    "show_overlay": True,
    "save_captures": True,     # keep a local-only clip per phrase so it can be corrected and trained on
    "motion_threshold": 2.0,   # visual VAD threshold (set by Calibrate)
    "lm_rescoring": True,      # decode with the word language model (ml/ctc_lm.py) instead of greedy CTC
}

# key -> (type, lo, hi). bool/str have no range.
SCHEMA = {
    "hotkey": (str, None, None),
    "typing": (bool, None, None),
    "min_confidence": (float, 0.0, 1.0),
    "max_delay_s": (float, 3.0, 30.0),
    "camera_index": (int, 0, 9),
    "show_overlay": (bool, None, None),
    "save_captures": (bool, None, None),
    "motion_threshold": (float, 0.1, 50.0),
    "lm_rescoring": (bool, None, None),
}


def load(path=CONFIG_PATH):
    """Tuning config (developer knobs)."""
    cfg = dict(TUNING)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            cfg.update({k: v for k, v in data.items() if k in TUNING})
    except (OSError, ValueError):
        pass
    return cfg


def atomic_write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".live-", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def coerce(key, value):
    """Return value coerced to the schema type or raise ValueError."""
    typ, lo, hi = SCHEMA[key]
    if typ is bool:
        if not isinstance(value, bool):
            raise ValueError("%s must be true or false" % key)
        return value
    if typ is str:
        if not isinstance(value, str) or not value.strip() or len(value) > 40:
            raise ValueError("%s must be a short text" % key)
        return value.strip()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a number" % key)
    if typ is int:
        if int(value) != value:
            raise ValueError("%s must be a whole number" % key)
        value = int(value)
    else:
        value = float(value)
    if value != value or not (lo <= value <= hi):
        raise ValueError("%s must be between %g and %g" % (key, lo, hi))
    return value


def sanitize_user(data):
    """Merge arbitrary dict onto defaults; invalid or unknown entries are dropped (unknown keys are kept verbatim)."""
    out = dict(USER_DEFAULTS)
    extra = {}
    if isinstance(data, dict):
        for k, v in data.items():
            if k in SCHEMA:
                try:
                    out[k] = coerce(k, v)
                except ValueError:
                    pass
            else:
                extra[k] = v
    out.update(extra)
    return out


def live_path(profile_dir):
    return os.path.join(profile_dir, "live.json")


def load_live(profile_dir, create=True):
    """Read <profile>/live.json. Creates it with defaults when missing/unreadable (if create)."""
    p = live_path(profile_dir)
    data, ok = None, False
    try:
        with open(p, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        ok = isinstance(data, dict)
    except (OSError, ValueError):
        pass
    cfg = sanitize_user(data if ok else None)
    if create and not ok:
        try:
            atomic_write_json(p, cfg)
        except OSError:
            pass
    return cfg


def save_live(profile_dir, cfg):
    atomic_write_json(live_path(profile_dir), cfg)
