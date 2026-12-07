"""Health check for the voice/lip model engine.

  python ml/doctor.py [--json] [--quick] [--profile-dir DIR] [--update-checksums]

--json   print ONE JSON object {"ok", "checks":[{id,title,status,detail,fix}], "elapsed"} on stdout, nothing else.
--quick  skip SHA-256 of unchanged model files (size+mtime cache in models/.verified.json), tiny model runs,
         and sample the profile clips instead of decoding all of them.
--profile-dir  also inspect a profile (read-only): manifest, clips, splits, labels, cache, checkpoints.
--update-checksums  re-record models/checksums.json after an intentional model change.
Exit code: 0 = no failures (warnings allowed), 1 = at least one fail.
"""
import argparse, base64, contextlib, hashlib, importlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))
import common                                              # noqa: E402
from common import ROOT, PRETRAINED, FEAT_DIM, MIN_FRAMES, VOCAB, find_ffmpeg, find_ffprobe  # noqa: E402

CHECKSUMS = PRETRAINED.parent / "checksums.json"
VERIFIED = PRETRAINED.parent / ".verified.json"
DERIVED = {"lipread_enc.onnx": "lipread_ctc.int8.onnx"}   # rebuilt by export_onnx.patch(); safe to delete
# Upstream facts read from the official pages on 2026-12-03 (see docs/models.md). Disk is compared against these.
UPSTREAM = {
    "lipread_ctc.int8.onnx": {"sha256": "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b", "size": 203357712,
                              "source": "huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx (LFS sha256)"},
    "face_landmarker.task": {"md5": "b0e7274907a1644404fef66b28dd6d85", "size": 3758596,
                             "source": "storage.googleapis.com/mediapipe-models/... (x-goog-hash md5)"},
    "tokens.json": {"git_blob_sha1": "d8b1a791d149559afe4b8bb5ccb68947539bbd6f", "size": 78452,
                    "source": "huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx (git blob id)"},
    "quantization.json": {"git_blob_sha1": "466e44066304a1d2bd1dba1b4c67fd48a3d6c076", "size": 1183,
                          "source": "huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx (git blob id)"},
}
ALLOWED_LABEL = re.compile(r"^[A-Za-z0-9 '’.,?!:;\-\"]+$")
CHECKS = []


# ------------------------------------------------------------------ plumbing
def check(id_, title):
    def deco(fn):
        CHECKS.append((id_, title, fn)); return fn
    return deco


def R(status, detail, fix=""):
    return dict(status=status, detail=detail, fix=fix)


def _sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def _upstream_digest(p, kind):
    data = Path(p).read_bytes() if kind != "sha256" else None
    if kind == "sha256": return _sha256(p)
    if kind == "md5": return hashlib.md5(data).hexdigest()
    if kind == "git_blob_sha1": return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _json_load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None


def _model_files():
    if not PRETRAINED.is_dir():
        return []
    return sorted(f for f in PRETRAINED.iterdir() if f.is_file())


# ------------------------------------------------------------------ checksums API (used by tests too)
def generate_checksums(pretrained=None, out=None):
    """Trust-on-first-use: record SHA-256 + size of every file in pretrained/, plus verifiable upstream facts."""
    pretrained = Path(pretrained or PRETRAINED); out = Path(out or CHECKSUMS)
    files = {}
    for f in sorted(pretrained.iterdir()):
        if not f.is_file() or f.name.endswith((".part", ".tmp", ".crdownload")):
            continue
        ent = dict(sha256=_sha256(f), size=f.stat().st_size)
        if f.name in DERIVED: ent["derived_from"] = DERIVED[f.name]
        up = UPSTREAM.get(f.name)
        if up:
            ent["upstream"] = dict(up)
        files[f.name] = ent
    common.atomic_json(out, dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"),
                                 note="trust-on-first-use; refresh with `python ml/doctor.py --update-checksums`", files=files))
    return files


def verify_file(path, entry, quick=False, verified_cache=None):
    """Return (status, detail). Size first (fast); then SHA-256 unless quick and the size+mtime cache matches."""
    p = Path(path)
    if not p.exists():
        return "fail", "missing"
    size = p.stat().st_size
    if size == 0:
        return "fail", "zero-byte file"
    if size != entry["size"]:
        kind = "truncated download" if size < entry["size"] else "larger than expected"
        return "fail", f"{kind}: {size} bytes on disk, expected {entry['size']}"
    cache = (verified_cache or {}).get(p.name, {})
    mtime = p.stat().st_mtime_ns
    if quick and cache.get("size") == size and cache.get("mtime_ns") == mtime and cache.get("sha256") == entry["sha256"]:
        return "ok", "size ok, hash verified earlier (unchanged)"
    h = _sha256(p)
    if h != entry["sha256"]:
        return "fail", f"SHA-256 mismatch (disk {h[:12]}..., expected {entry['sha256'][:12]}...): file is corrupt or was replaced"
    if verified_cache is not None:
        verified_cache[p.name] = dict(size=size, mtime_ns=mtime, sha256=h, verified_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    return "ok", f"size + SHA-256 ok ({size/1e6:.1f} MB)"


# ------------------------------------------------------------------ environment checks
@check("python", "Python version")
def c_python(ctx):
    v = sys.version_info
    if v < (3, 10):
        return R("fail", f"Python {v.major}.{v.minor} is too old (need 3.10+).", "Recreate the venv with a newer Python: python -m venv ml\\.venv")
    return R("ok", f"Python {v.major}.{v.minor}.{v.micro} ({sys.executable})")


@check("venv", "Virtual environment")
def c_venv(ctx):
    vp = ML / ".venv" / "Scripts" / "python.exe"
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    exe = os.path.normcase(os.path.abspath(sys.executable))
    app_py = os.environ.get("LIP_ENGINE_PY")
    if (app_py and os.path.normcase(os.path.abspath(app_py)) == exe) or "lip-recorder-engine" in exe:
        return R("ok", "running inside the app's own Python engine")   # installed app: no ml/.venv by design
    if not vp.exists():
        return R("fail", f"{vp} not found.", "Create it: python -m venv ml\\.venv && ml\\.venv\\Scripts\\pip install -r ml\\requirements.txt")
    if not in_venv:
        return R("warn", "venv exists but this check is running under another Python; results may differ from the app.",
                 "Run doctor with ml\\.venv\\Scripts\\python.exe ml\\doctor.py")
    return R("ok", "running inside ml/.venv")


def _parse_req(line):
    line = line.split("#")[0].strip()
    if not line: return None
    m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:(>=|==|<=|>|<|~=)\s*([\w.]+))?", line)
    return m.groups() if m else None


def _vtuple(s):
    return tuple(int(x) for x in re.findall(r"\d+", s)[:4])


IMPORT_NAME = {"opencv-python": "cv2", "pillow": "PIL"}
DEV_ONLY = {"pytest"}


@check("packages", "Python packages")
def c_packages(ctx):
    from importlib import metadata
    req = ML / "requirements.txt"
    if not req.exists():
        return R("fail", "ml/requirements.txt missing.", "Restore requirements.txt from the project.")
    bad, warn, ok = [], [], []
    for line in req.read_text(encoding="utf-8").splitlines():
        pr = _parse_req(line)
        if not pr: continue
        name, op, ver = pr
        mod = IMPORT_NAME.get(name.lower(), name.replace("-", "_"))
        try:
            m = importlib.import_module(mod)
        except ImportError as e:
            (warn if name.lower() in DEV_ONLY else bad).append(f"{name}: not importable ({e})"); continue
        except Exception as e:          # DLL load failed, OSError, etc.
            bad.append(f"{name}: failed to load ({type(e).__name__}: {str(e)[:160]}) - usually a missing Visual C++ runtime or a broken wheel"); continue
        try:
            have = metadata.version(name)
        except Exception:
            have = getattr(m, "__version__", "?")
        if op in (">=", "==") and have != "?" and ver:
            ok_v = _vtuple(have) >= _vtuple(ver) if op == ">=" else _vtuple(have)[:len(_vtuple(ver))] == _vtuple(ver)
            if not ok_v:
                bad.append(f"{name} {have} does not satisfy {op}{ver}"); continue
        ok.append(f"{name} {have}")
    if bad:
        return R("fail", "; ".join(bad), "Reinstall: ml\\.venv\\Scripts\\pip install --force-reinstall -r ml\\requirements.txt "
                                           "(for a DLL error also install the Microsoft Visual C++ 2015-2022 Redistributable)")
    if warn:
        return R("warn", "; ".join(warn) + " | ok: " + ", ".join(ok), "pip install pytest (only needed to run ml/tests)")
    return R("ok", ", ".join(ok))


@check("checksums", "Pretrained model files (size + SHA-256)")
def c_checksums(ctx):
    files = _model_files()
    if not PRETRAINED.is_dir():
        return R("fail", f"{PRETRAINED} does not exist.", "Run: python ml/export_onnx.py --download")
    leftovers = [f.name for f in files if f.name.endswith((".part", ".tmp", ".crdownload"))]
    spec = _json_load(CHECKSUMS)
    if spec is None:
        return R("fail", f"{CHECKSUMS} missing.", "Generate it from the files on disk (trust-on-first-use): python ml/doctor.py --update-checksums")
    entries = spec.get("files", {})
    ver = _json_load(VERIFIED) or {}
    fails, loud, oks = [], [], []
    for name, ent in entries.items():
        st, detail = verify_file(PRETRAINED / name, ent, ctx["quick"], ver)
        if st != "ok":
            tail = f" (derived file: delete it and it is rebuilt from {DERIVED[name]})" if name in DERIVED else ""
            fails.append(f"{name}: {detail}{tail}")
        else:
            oks.append(name)
        up = ent.get("upstream")
        if up and st == "ok" and (PRETRAINED / name).exists():
            # disk already matches our recorded hash; make sure the recorded hash still equals the official one
            for kind in ("sha256", "md5", "git_blob_sha1"):
                if kind in up and not (ctx["quick"] and kind != "sha256" and (PRETRAINED / name).stat().st_size > 50e6):
                    try:
                        got = _upstream_digest(PRETRAINED / name, kind)
                    except OSError as e:
                        continue
                    if got != up[kind]:
                        loud.append(f"{name}: UPSTREAM HASH MISMATCH ({kind} disk {got[:12]}... vs official {up[kind][:12]}... from {up.get('source')}). "
                                    "The file is not the published model.")
    unlisted = [f.name for f in files if f.name not in entries and f.name not in leftovers]
    try:
        common.atomic_json(VERIFIED, ver)
    except OSError:
        pass
    if fails or loud or leftovers:
        det = "; ".join(loud + fails + [f"{n}: partial download leftover" for n in leftovers])
        return R("fail", det, "Delete the bad file(s) and re-download: python ml/export_onnx.py --download. "
                              "If you replaced a model on purpose: python ml/doctor.py --update-checksums")
    if unlisted:
        return R("warn", f"{', '.join(unlisted)} not in checksums.json; ok: {', '.join(oks)}",
                 "If intentional: python ml/doctor.py --update-checksums")
    return R("ok", f"{len(oks)} files verified: {', '.join(oks)}")


@check("onnx", "ONNX Runtime + encoder")
def c_onnx(ctx):
    import numpy as np
    import onnxruntime as ort
    enc = common.ENC_FEAT if common.ENC_FEAT.exists() else common.ENC_RAW
    if not enc.exists():
        return R("fail", f"encoder {common.ENC_FEAT.name} / {common.ENC_RAW.name} not found in {PRETRAINED}.", "python ml/export_onnx.py --download")
    t0 = time.time()
    try:
        so = ort.SessionOptions(); so.log_severity_level = 3
        sess = ort.InferenceSession(str(enc), so, providers=["CPUExecutionProvider"])
    except Exception as e:
        return R("fail", f"{enc.name} failed to load: {type(e).__name__}: {str(e)[:200]} (opset/provider problem or a corrupt file)",
                 f"Delete {enc.name} and re-download/rebuild (python ml/export_onnx.py --download), or update onnxruntime.")
    T = 16 if ctx["quick"] else 50
    x = np.random.default_rng(0).integers(0, 255, (T, 88, 88), dtype=np.uint8)
    x = ((x.astype(np.float32) / 255 - 0.421) / 0.165)[None, None]
    t1 = time.time()
    try:
        outs = sess.run(None, {sess.get_inputs()[0].name: x})
    except Exception as e:
        return R("fail", f"forward pass failed: {type(e).__name__}: {str(e)[:200]}", "Reinstall onnxruntime (pip install --force-reinstall onnxruntime) or re-download the encoder.")
    dt = time.time() - t1
    names = [o.name for o in sess.get_outputs()]
    feat = outs[names.index("features")] if "features" in names else None
    logp = outs[names.index("log_probs")] if "log_probs" in names else None
    try:
        vocab = len(common.read_json(common.TOKENS))
    except Exception:
        vocab = None
    problems = []
    if feat is None:
        problems.append("no 'features' output (not the patched encoder)")
    else:
        feat = np.asarray(feat)
        if feat.shape[-1] != FEAT_DIM or feat.shape[-2] != T: problems.append(f"features shape {feat.shape}, expected (*,{T},{FEAT_DIM})")
        if not np.isfinite(feat).all(): problems.append("features contain NaN/Inf")
    if logp is not None:
        logp = np.asarray(logp)
        if vocab and logp.shape[-1] != vocab: problems.append(f"log_probs dim {logp.shape[-1]} != tokens.json size {vocab}")
        if not np.isfinite(logp).all(): problems.append("log_probs contain NaN/Inf")
    if problems:
        return R("fail", "; ".join(problems), "The encoder or tokens.json is the wrong version: re-download with python ml/export_onnx.py --download")
    prov = sess.get_providers()[0]
    return R("ok", f"{enc.name}: {T} frames -> features {tuple(feat.shape)}, vocab {vocab}; provider {prov}; load {t1-t0:.2f}s, run {dt*1000:.0f} ms; onnxruntime {ort.__version__}")


@check("mediapipe", "MediaPipe face landmarker")
def c_mediapipe(ctx):
    import numpy as np, cv2
    if not common.FACE_TASK.exists() or common.FACE_TASK.stat().st_size == 0:
        return R("fail", f"{common.FACE_TASK} missing or empty.", "Download face_landmarker.task (URL in ml/mouth.py) into ml/models/pretrained/")
    try:
        import mouth
        img = np.full((480, 640, 3), 90, np.uint8)
        cv2.ellipse(img, (320, 240), (110, 150), 0, 0, 360, (170, 190, 220), -1)
        cv2.circle(img, (280, 200), 12, (30, 30, 30), -1); cv2.circle(img, (360, 200), 12, (30, 30, 30), -1)
        cv2.ellipse(img, (320, 310), (40, 14), 0, 0, 360, (60, 60, 160), -1)
        t = time.time()
        crops, valid = mouth.crop_mouth_frames([img] * 3, return_valid=True)
        if crops.shape != (3, 96, 96): return R("fail", f"unexpected crop shape {crops.shape}", "Reinstall mediapipe.")
        return R("ok", f"landmarker loaded and ran on a synthetic image ({(time.time()-t)*1000:.0f} ms; face found in {int(valid.sum())}/3 synthetic frames)")
    except Exception as e:
        return R("fail", f"{type(e).__name__}: {str(e)[:220]}",
                 "Reinstall mediapipe; if the path has non-ASCII characters, move the project to a plain path. Re-download face_landmarker.task if it is corrupt.")


@check("torch", "PyTorch adapter forward/backward")
def c_torch(ctx):
    import torch
    from adapter import Adapter
    torch.manual_seed(0)
    m = Adapter(hidden=32)
    x = torch.randn(2, 20, FEAT_DIM); lens = torch.tensor([20, 14])
    lp, ol = m(x, lens)
    tgt = torch.randint(1, len(VOCAB), (2, 5))
    loss = torch.nn.CTCLoss(zero_infinity=True)(lp.transpose(0, 1), tgt, ol, torch.tensor([5, 5]))
    loss.backward()
    gs = [p.grad for p in m.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not all(torch.isfinite(g).all() for g in gs):
        return R("fail", "forward/backward produced NaN/Inf with random data.", "Reinstall torch (CPU build).")
    return R("ok", f"torch {torch.__version__}: loss {loss.item():.2f}, grads finite")


@check("ffmpeg", "ffmpeg / ffprobe")
def c_ffmpeg(ctx):
    ff = find_ffmpeg()
    if not ff:
        return R("fail", "ffmpeg not found (env FFMPEG, resources/bin, or PATH).",
                 "Set the FFMPEG environment variable to the full path of ffmpeg.exe, or install ffmpeg.")
    try:
        def run(*a): return subprocess.run([ff, "-hide_banner", *a], capture_output=True, text=True, timeout=30, errors="replace",
                                           creationflags=0x08000000 if os.name == "nt" else 0)
        v = run("-version")
        if v.returncode != 0: return R("fail", f"{ff} did not run (exit {v.returncode}): {v.stderr[:150]}", "Reinstall ffmpeg.")
        enc = run("-encoders").stdout; mux = run("-muxers").stdout
    except Exception as e:
        return R("fail", f"{ff}: {type(e).__name__}: {e}", "Reinstall ffmpeg or fix the FFMPEG path.")
    miss = []
    if not re.search(r"\blibx264\b|\bh264_(mf|nvenc|qsv|amf)\b", enc): miss.append("h264 encoder (libx264)")
    if not re.search(r"\bmp4\b", mux): miss.append("mp4 muxer")
    if miss:
        return R("fail", f"{ff} lacks: {', '.join(miss)}.", "Use a full ffmpeg build (gyan.dev 'essentials' includes libx264).")
    fp = find_ffprobe()
    note = f"ffprobe at {fp}" if fp else "no ffprobe (not needed: clips are probed with OpenCV)"
    return R("ok", f"{v.stdout.splitlines()[0][:60]}; h264 + mp4 ok; {note}")


@check("system", "Disk, memory, CPU")
def c_system(ctx):
    import ctypes
    out, status, fix = [], "ok", ""
    paths = {"project": ROOT, "temp": Path(tempfile.gettempdir())}
    if ctx.get("profile"): paths["profile"] = ctx["profile"]
    for k, p in paths.items():
        try:
            free = shutil.disk_usage(p if Path(p).exists() else ROOT).free / 1e9
        except OSError:
            continue
        out.append(f"{k} disk {free:.1f} GB free")
        if free < 0.5: status, fix = "fail", f"Free up disk space on the {k} drive (need > 0.5 GB for features and checkpoints)."
        elif free < 5 and status == "ok": status, fix = "warn", f"Low disk space on the {k} drive."
    ram = None
    try:
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
            s = MS(); s.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); ram = s.ap / 1e9
        else:
            ram = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except Exception:
        pass
    if ram is not None:
        out.append(f"RAM {ram:.1f} GB free")
        if ram < 0.7: status, fix = "fail", "Close other programs: under 0.7 GB RAM free; the encoder needs about 1 GB."
        elif ram < 2 and status == "ok": status, fix = "warn", "Low free RAM; close heavy apps before training."
    out.append(f"{os.cpu_count()} CPU threads")
    return R(status, ", ".join(out), fix)


@check("paths", "Windows path safety (spaces / Unicode / long paths)")
def c_paths(ctx):
    notes, status, fix = [], "ok", ""
    for label, p in (("project", ROOT), ("profile", ctx.get("profile"))):
        if not p: continue
        s = str(p)
        if " " in s: notes.append(f"{label} path contains a space (handled: all subprocess calls pass argument lists)")
        if not s.isascii():
            notes.append(f"{label} path has non-ASCII characters"); status, fix = "warn", "If mediapipe/OpenCV fail to open files, move the project to a plain ASCII path."
        if len(s) > 200:
            notes.append(f"{label} path is {len(s)} characters long"); status, fix = "warn", "Shorten the path: Windows breaks above 260 characters."
    # real round trip through a temp dir with a space and a non-ASCII char
    import numpy as np, cv2
    with tempfile.TemporaryDirectory(prefix="lip doctor é ") as d:
        f = Path(d) / "t ü.npy"
        np.save(f, np.zeros(3)); np.load(f)
        v = Path(d) / "clip t.avi"
        w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
        for _ in range(3): w.write(np.zeros((32, 32, 3), np.uint8))
        w.release()
        cap = cv2.VideoCapture(str(v)); okv = cap.isOpened() and cap.read()[0]; cap.release()
        if not okv:
            return R("warn", "OpenCV could not read a video from a path with a space/accent.", "Keep the project/profile under ASCII paths.")
        notes.append("file + video round trip with space/accent in the path ok")
    return R(status, "; ".join(notes), fix)


# ------------------------------------------------------------------ profile checks (read-only)
def _manifest_rows(profile):
    rows, bad = [], []
    for mf in sorted((profile / "dataset").glob("*/manifest.jsonl")):
        for ln, line in enumerate(mf.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
            if not line.strip(): continue
            try:
                c = json.loads(line)
                if not isinstance(c, dict) or "clip_id" not in c or "clip" not in c: raise ValueError("missing clip_id/clip")
                c["_mf"] = mf; c["_ln"] = ln; rows.append(c)
            except ValueError as e:
                bad.append(f"{mf.parent.name}/manifest.jsonl:{ln} ({e})")
    return rows, bad


def _approved(rows):
    return [c for c in rows if c.get("approved") and not c.get("excluded")]


def _clip_path(c, profile):
    p = c["_mf"].parent / c["clip"]
    return p if p.exists() else profile / c["clip"]


@check("profile.manifest", "Profile manifest")
def p_manifest(ctx):
    pr = ctx["profile"]
    if not (pr / "dataset").is_dir():
        return R("warn", f"{pr}\\dataset not found (nothing recorded yet).", "Record and label some takes first.")
    rows, bad = _manifest_rows(pr)
    ctx["rows"] = rows
    ids = [c["clip_id"] for c in rows]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    if bad:
        return R("warn", f"{len(bad)} unparsable manifest line(s): {'; '.join(bad[:3])}", "They are ignored by the trainer; repair or delete those lines (a half-written last line is normal after a crash).")
    if dups:
        return R("fail", f"duplicate clip_id(s): {', '.join(dups[:5])}", "Re-run the Label step; duplicates make the same clip train and validate.")
    if not rows:
        return R("warn", "manifest is empty.", "Record and label some takes first.")
    ap = _approved(rows)
    return R("ok", f"{len(rows)} lines, {len(ap)} approved, no duplicates")


@check("profile.clips", "Profile clips decode")
def p_clips(ctx):
    import cv2
    pr = ctx["profile"]; ap = _approved(ctx.get("rows", []))
    if not ap: return R("ok", "no approved clips yet")
    sample = ap[:5] if ctx["quick"] else ap
    probs = []
    for c in sample:
        p = _clip_path(c, pr)
        if not p.exists(): probs.append(f"{c['clip_id']}: file missing"); continue
        if p.stat().st_size == 0: probs.append(f"{c['clip_id']}: zero-byte file"); continue
        cap = cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened(): probs.append(f"{c['clip_id']}: cannot open (corrupt/unsupported)"); continue
            fps = cap.get(cv2.CAP_PROP_FPS); w = cap.get(cv2.CAP_PROP_FRAME_WIDTH); h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            n = 0
            while n < 4000 and cap.read()[0]: n += 1
            if w < 64 or h < 64: probs.append(f"{c['clip_id']}: tiny resolution {int(w)}x{int(h)}")
            elif n < MIN_FRAMES: probs.append(f"{c['clip_id']}: only {n} decodable frames (< {MIN_FRAMES})")
            elif not (fps == fps and 1 <= fps <= 240): probs.append(f"{c['clip_id']}: odd fps {fps} (will assume 30)")
        finally:
            cap.release()
    if probs:
        frac = len(probs) / len(sample)
        return R("fail" if frac > 0.2 else "warn", f"{len(probs)}/{len(sample)} clip(s) have problems: {'; '.join(probs[:4])}",
                 "Extraction skips these automatically. Re-record them or mark them excluded in the Label step; over 20% bad will stop the pipeline.")
    return R("ok", f"{len(sample)} clip(s) decode, >= {MIN_FRAMES} frames, sane fps/resolution" + (" (sampled)" if ctx["quick"] else ""))


@check("profile.splits", "Profile splits and labels")
def p_splits(ctx):
    ap = _approved(ctx.get("rows", []))
    if not ap: return R("ok", "no approved clips yet")
    from collections import defaultdict
    by_take = defaultdict(set)
    for c in ap: by_take[c.get("take_id", c["clip_id"])].add(c.get("split"))
    spread = [t for t, s in by_take.items() if len(s) > 1]
    sp = {s: sum(1 for c in ap if c.get("split") == s) for s in ("train", "val", "test")}
    probs, warns = [], []
    if spread: probs.append(f"{len(spread)} take(s) spread across splits (leaks val/test): {', '.join(spread[:3])}")
    if sp["train"] == 0: probs.append("no train clips")
    if sp["val"] == 0: warns.append("no val clips (training needs at least one)")
    if sp["test"] == 0: warns.append("no test clips")
    odd = {c.get("split") for c in ap} - {"train", "val", "test"}
    if odd: warns.append(f"unknown split name(s): {odd}")
    badtxt = []
    for c in ap:
        t = str(c.get("text", ""))
        if not common.encode_text(t): badtxt.append(f"{c['clip_id']}: no usable characters")
        elif not ALLOWED_LABEL.match(t): badtxt.append(f"{c['clip_id']}: unusual characters {sorted({ch for ch in t if not ALLOWED_LABEL.match(ch)})[:4]}")
    empty = [b for b in badtxt if "no usable" in b]
    if empty: probs.append(f"{len(empty)} approved clip(s) with empty label text: {empty[0]}")
    other = [b for b in badtxt if "unusual" in b]
    if other: warns.append(f"{len(other)} label(s) with unusual characters (stripped when training): {other[0]}")
    det = f"train {sp['train']} / val {sp['val']} / test {sp['test']}"
    if probs: return R("fail", det + "; " + "; ".join(probs + warns), "Fix labels / splits in the Label step (split by take, never by clip).")
    if warns: return R("warn", det + "; " + "; ".join(warns), "Approve a few more clips so val and test are non-empty.")
    return R("ok", det)


@check("profile.cache", "Profile feature cache")
def p_cache(ctx):
    import numpy as np
    cd = ctx["profile"] / "cache"
    if not cd.is_dir(): return R("ok", "no cache yet")
    files = sorted(cd.glob("*.npy")); crops = sorted((cd / "crops").glob("*.npz")) if (cd / "crops").is_dir() else []
    if ctx["quick"]: files, crops = files[:40], crops[:20]
    bad, parts = [], list(cd.rglob("*.tmp")) + list(cd.rglob("*.part"))
    for f in files:
        try:
            a = np.load(f, allow_pickle=False)
            if a.ndim != 2 or a.shape[1] != FEAT_DIM: bad.append(f"{f.name}: shape {a.shape}")
            elif not np.isfinite(a).all(): bad.append(f"{f.name}: NaN/Inf values")
        except Exception as e:
            bad.append(f"{f.name}: unreadable ({type(e).__name__})")
    for f in crops:
        try:
            z = np.load(f); c, v = z["crops"], z["valid"]
            if c.ndim != 3 or len(c) != len(v): bad.append(f"crops/{f.name}: bad layout")
        except Exception as e:
            bad.append(f"crops/{f.name}: unreadable ({type(e).__name__})")
    if bad or parts:
        det = (f"{len(bad)} corrupt cache file(s): {'; '.join(bad[:4])}" if bad else "") + (f" {len(parts)} stale temp file(s)" if parts else "")
        return R("warn", det.strip(), "Re-run feature extraction: corrupt entries are deleted and rebuilt automatically (extract_features.py).")
    return R("ok", f"{len(files)} feature file(s) and {len(crops)} crop file(s) load, finite, {FEAT_DIM}-d")


@check("profile.models", "Profile trained model")
def p_models(ctx):
    import torch
    md = ctx["profile"] / "models"
    lj = md / "latest.json"
    if not lj.exists(): return R("ok", "no trained model yet (zero-shot only)")
    try:
        ptr = json.loads(lj.read_text(encoding="utf-8-sig")); f = md / ptr["checkpoint"]
    except Exception as e:
        return R("fail", f"latest.json unreadable: {e}", "Re-run train_adapter.py (it rewrites latest.json atomically).")
    if not f.exists(): return R("fail", f"latest.json points to missing {ptr['checkpoint']}.", "Restore the checkpoint from a backup or retrain.")
    try:
        from adapter import Adapter
        ck = torch.load(f, map_location="cpu", weights_only=False)
        if list(ck.get("vocab", VOCAB)) != list(VOCAB): return R("fail", "checkpoint vocabulary differs from this code.", "Retrain.")
        m = Adapter(**ck["cfg"]); m.load_state_dict(ck["state"])
        if not all(torch.isfinite(v).all() for v in ck["state"].values() if v.is_floating_point()):
            return R("fail", "checkpoint has NaN/Inf weights.", "Retrain; this model is unusable.")
        if ptr.get("epoch") is not None and ck.get("epoch") != ptr.get("epoch"):
            return R("warn", f"latest.json epoch {ptr.get('epoch')} != checkpoint epoch {ck.get('epoch')}", "Retrain to resync.")
    except Exception as e:
        return R("fail", f"{ptr['checkpoint']} does not load: {type(e).__name__}: {str(e)[:160]}", "Retrain with train_adapter.py (the old model cannot be used).")
    return R("ok", f"{ptr['checkpoint']} loads, finite weights, matches latest.json (epoch {ptr.get('epoch')})")


# ------------------------------------------------------------------ runner
def run_checks(quick=False, profile=None):
    ctx = dict(quick=quick, profile=Path(profile) if profile else None)
    out = []
    for id_, title, fn in CHECKS:
        if id_.startswith("profile.") and not ctx["profile"]:
            continue
        t = time.time()
        try:
            r = fn(ctx)
        except Exception as e:      # a check must never crash the doctor
            r = R("fail", f"check crashed: {type(e).__name__}: {str(e)[:200]}", "Report this; see the message above.")
        out.append(dict(id=id_, title=title, status=r["status"], detail=r["detail"], fix=r.get("fix", ""), seconds=round(time.time() - t, 2)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--profile-dir"); ap.add_argument("--update-checksums", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    with contextlib.redirect_stdout(sys.stderr):        # libraries must not pollute stdout (JSON mode)
        if a.update_checksums:
            files = generate_checksums()
            print(f"wrote {CHECKSUMS} ({len(files)} files)")
            if VERIFIED.exists():
                try: VERIFIED.unlink()
                except OSError: pass
        checks = run_checks(a.quick, a.profile_dir)
    res = dict(ok=not any(c["status"] == "fail" for c in checks), checks=checks, elapsed=round(time.time() - t0, 2))
    if a.json:
        sys.stdout.write(json.dumps(res) + "\n")
    else:
        mark = {"ok": " ok ", "warn": "WARN", "fail": "FAIL"}
        for c in checks:
            print(f"[{mark[c['status']]}] {c['title']}: {c['detail']}")
            if c["status"] != "ok" and c["fix"]: print(f"       fix: {c['fix']}")
        n = lambda s: sum(c["status"] == s for c in checks)
        print(f"\n{'HEALTHY' if res['ok'] else 'PROBLEMS FOUND'}: {n('ok')} ok, {n('warn')} warn, {n('fail')} fail ({res['elapsed']} s)")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as e:
        if "--json" in sys.argv:
            print(json.dumps(dict(ok=False, checks=[dict(id="doctor", title="Doctor", status="fail", detail=f"{type(e).__name__}: {e}", fix="Reinstall the ml venv.")], elapsed=0)))
        else:
            print(f"doctor crashed: {type(e).__name__}: {e}")
        sys.exit(1)
