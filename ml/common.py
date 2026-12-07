"""Shared constants and helpers for the ml/ package."""
import json, os, re, time
from pathlib import Path

ML = Path(__file__).resolve().parent
ROOT = ML.parent
# Per-person profile: LIP_PROFILE_DIR (set by the app). Unset = original layout (dataset/ in ROOT, ml/models, ml/cache).
_PD = os.environ.get("LIP_PROFILE_DIR")
DATA_ROOT = Path(_PD) if _PD else ROOT
MODELS = Path(_PD) / "models" if _PD else ML / "models"
CACHE = Path(_PD) / "cache" if _PD else ML / "cache"
PRETRAINED = Path(os.environ["LIP_PRETRAINED_DIR"]) if os.environ.get("LIP_PRETRAINED_DIR") else ML / "models" / "pretrained"
ENC_RAW = PRETRAINED / "lipread_ctc.int8.onnx"
ENC_FEAT = PRETRAINED / "lipread_enc.onnx"   # same graph + 768-d feature output (see export_onnx.py)
TOKENS = PRETRAINED / "tokens.json"
FACE_TASK = PRETRAINED / "face_landmarker.task"
ENC_FPS = 25.0
FEAT_DIM = 768
CROP = 88            # the pretrained encoder takes 88x88 (center crop of the 96x96 mouth patch)

VOCAB = ["<blank>"] + list("abcdefghijklmnopqrstuvwxyz0123456789 '")
C2I = {c: i for i, c in enumerate(VOCAB)}


class ModelNotReady(RuntimeError):
    pass


MIN_FRAMES = 8        # shortest clip (25 fps frames) we feed to the encoder / adapter
MAX_VIDEO_FRAMES = int(os.environ.get("LIP_MAX_VIDEO_FRAMES", "36000"))   # ~20 min @ 30 fps; longer = refuse (RAM)


def norm_text(s: str) -> str:
    s = s.lower().replace("\u2019", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def encode_text(s):
    return [C2I[c] for c in norm_text(s) if c in C2I]


def _edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def wer_counts(ref, hyp):
    r, h = norm_text(ref).split(), norm_text(hyp).split()
    return _edit(r, h), len(r)


def cer_counts(ref, hyp):
    r, h = norm_text(ref), norm_text(hyp)
    return _edit(r, h), len(r)


class ErrAcc:
    """Accumulates corpus-level WER/CER."""
    def __init__(self): self.we = self.wn = self.ce = self.cn = self.n = 0
    def add(self, ref, hyp):
        e, n = wer_counts(ref, hyp); self.we += e; self.wn += n
        e, n = cer_counts(ref, hyp); self.ce += e; self.cn += n; self.n += 1
    @property
    def wer(self): return self.we / max(self.wn, 1)
    @property
    def cer(self): return self.ce / max(self.cn, 1)
    def __str__(self): return f"n={self.n} WER={self.wer*100:.1f}% CER={self.cer*100:.1f}%"


def kind(take_type: str) -> str:
    return "silent" if str(take_type).startswith("silent") else "spoken"


def stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


# ---------------------------------------------------------------- atomic writes / safe loads
def atomic_write(path, data):
    """Write bytes/str to path via path.tmp + os.replace so a crash never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        if isinstance(data, str):
            tmp.write_text(data, encoding="utf-8")
        else:
            tmp.write_bytes(data)
        _replace(tmp, path)
    finally:
        if tmp.exists():
            try: tmp.unlink()
            except OSError: pass


def _replace(tmp, path):
    for i in range(6):   # Windows: target briefly locked by AV / indexer / the app reading it
        try:
            os.replace(tmp, path); return
        except PermissionError:
            if i == 5: raise
            time.sleep(0.2 * (i + 1))


def atomic_json(path, obj, **kw):
    atomic_write(path, json.dumps(obj, **({"indent": 1} | kw)))


def atomic_save(path, writer):
    """writer(file_obj) writes binary content (np.save, torch.save ...); published atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            writer(f)
        _replace(tmp, path)
    finally:
        if tmp.exists():
            try: tmp.unlink()
            except OSError: pass


def atomic_npy(path, arr):
    import numpy as np
    atomic_save(path, lambda f: np.save(f, arr))


def atomic_npz(path, **arrs):
    import numpy as np
    atomic_save(path, lambda f: np.savez_compressed(f, **arrs))


def load_feat(path, dim=FEAT_DIM, delete_corrupt=True):
    """Load a cached feature file [T, dim] as float32. Returns None (and deletes the file) if corrupt/non-finite."""
    import numpy as np
    path = Path(path)
    try:
        a = np.load(path, allow_pickle=False)
        if a.ndim != 2 or a.shape[1] != dim or a.shape[0] < 1 or not np.isfinite(a).all():
            raise ValueError(f"bad shape/values {a.shape}")
        return a.astype(np.float32)
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"[cache] corrupt {path.name} ({type(e).__name__}: {str(e)[:80]}); deleted, will be regenerated", flush=True)
        if delete_corrupt:
            try: path.unlink()
            except OSError: pass
        return None


# ---------------------------------------------------------------- batch bookkeeping
class BatchStats:
    """Per-item failure isolation: one bad clip never aborts the batch; too many bad ones fails the run."""
    def __init__(self, name, max_fail_frac=0.2):
        self.name, self.max_fail_frac = name, max_fail_frac
        self.ok = 0; self.skipped = []; self.cached = 0

    def good(self, n=1): self.ok += n

    def skip(self, item_id, reason):
        reason = " ".join(str(reason).split())[:300]
        self.skipped.append((str(item_id), reason))
        print(f"[skip] {item_id} {reason}", flush=True)

    @property
    def attempted(self): return self.ok + len(self.skipped)

    def exit_code(self):
        """0 ok; 1 too many failures or none succeeded (when anything was attempted)."""
        if self.attempted == 0:
            return 0
        if self.ok == 0:
            return 1
        return 1 if len(self.skipped) / self.attempted > self.max_fail_frac else 0

    def finish(self):
        """Print summary, return exit code."""
        n = len(self.skipped)
        print(f"{self.name} summary: {self.ok} ok, {n} skipped, {self.cached} already cached", flush=True)
        code = self.exit_code()
        if code:
            why = "none succeeded" if self.ok == 0 else f"{n} of {self.attempted} failed (> {int(self.max_fail_frac*100)}%)"
            print(f"ERROR: {self.name} failed: {why}. First problems: " +
                  "; ".join(f"{i}: {r}" for i, r in self.skipped[:3]) +
                  ". Run `python ml/doctor.py` for a health check.", flush=True)
        return code


# ---------------------------------------------------------------- external tools
def find_ffmpeg(name="ffmpeg"):
    """Same lookup as paths.mjs: env FFMPEG, resources/bin, then PATH."""
    import shutil
    exe = name + (".exe" if os.name == "nt" else "")
    cands = []
    env = os.environ.get("FFMPEG")
    if env:
        e = Path(env)
        c = e if name == "ffmpeg" else e.with_name(exe)
        return str(c) if c.is_file() else None      # an explicit FFMPEG wins exclusively (as in server.mjs)
    cands.append(ROOT / "resources" / "bin" / exe)
    for c in cands:
        if c.is_file():
            return str(c)
    return shutil.which(name)


def find_ffprobe():
    return find_ffmpeg("ffprobe")
