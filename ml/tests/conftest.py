"""Shared fixtures. Everything runs on throwaway synthetic data in pytest temp dirs; the real profiles/ data/ dataset/
folders are never touched (LIP_PROFILE_DIR always points at a temp profile)."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))
PY = sys.executable
PHRASES = ["open the project folder", "send the report today", "call the team", "search for the studio",
           "email the design team", "open the report", "send the folder", "call the studio"]


def write_clip(path, frames=40, size=96, seed=0, fourcc="mp4v"):
    import cv2
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 25.0, (size, size))
    base = rng.integers(40, 200, (size, size), dtype=np.uint8)
    for i in range(frames):
        g = np.roll(base, i, axis=1)
        w.write(np.stack([g, g, g], -1))
    w.release()


def make_profile(root, n_train=8, n_val=2, n_test=2, silent=True):
    """Synthetic profile: dataset/local-only/{manifest.jsonl,clips/*.mp4} of fake 96x96 'mouth crop' videos."""
    root = Path(root); d = root / "dataset" / "local-only"
    rows = []
    k = 0
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for _ in range(n):
            cid = f"t-{k:03d}-001"
            write_clip(d / "clips" / f"{cid}.mp4", seed=k)
            rows.append(dict(clip_id=cid, clip=f"clips/{cid}.mp4", take_id=f"t-{k:03d}",
                             take_type="silent-scripted" if silent and k % 2 == 0 else "spoken-scripted",
                             tag="local-only", text=PHRASES[k % len(PHRASES)], duration=1.6, approved=True,
                             split=split)); k += 1
    (d / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def run_py(script, *args, profile=None, env=None, timeout=600):
    e = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    e.pop("LIP_PROFILE_DIR", None)
    if profile is not None:
        e["LIP_PROFILE_DIR"] = str(profile)
    e.update(env or {})
    return subprocess.run([PY, str(ML / script), *map(str, args)], cwd=ML, env=e, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


@pytest.fixture
def profile(tmp_path):
    p = tmp_path / "prof ile"           # space on purpose
    make_profile(p)
    return p
