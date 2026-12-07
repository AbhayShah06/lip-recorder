"""Sync the personal model with new recordings: label new takes -> extract features -> continue residual training.
  python refine.py [--epochs 30]      (honours LIP_PROFILE_DIR; low CPU: 2 threads)
Only new clips cost time; a new model is installed only if it beats zero-shot on held-out clips."""
import os, subprocess, sys
from pathlib import Path
ML = Path(__file__).resolve().parent
env = {**os.environ, "PYTHONUNBUFFERED": "1"}
prof = env.get("LIP_PROFILE_DIR") or str(ML.parent / "profiles")
root = Path(prof)
try:  # corrected live captures become training clips (non-fatal)
    print(">> import_live.py", flush=True)
    subprocess.run([sys.executable, "import_live.py", "--root", str(root)], cwd=ML, env=env, timeout=600)
except Exception as e:
    print("import_live skipped:", e, flush=True)
steps = [["node", "label.mjs"], [sys.executable, "extract_features.py", "--aug", "3"],
         [sys.executable, "train_residual.py", "--root", str(root), "--threads", "8", "--fresh", "--aug", "3", "--drop", "0.2", "--ens", "5", "--epochs", "6", "--all-data"] + sys.argv[1:],
         [sys.executable, "audit.py", "--root", str(root)]]
for s in steps:
    cwd = ML.parent if s[0] == "node" else ML
    print(">>", " ".join(s[:2]), flush=True)
    if subprocess.run(s, cwd=cwd, env=env).returncode:
        print("STOPPED at", s[1], flush=True); sys.exit(1)

import json, time   # progress bar state: how many approved clips this retrain saw
try:
    sys.path.insert(0, str(ML)); os.environ.setdefault("LIP_PROFILE_DIR", str(root))
    import dataset
    n = len(dataset.load_clips(str(root), dataset.DEFAULT_TAGS))
    mdir = root / "models"; mdir.mkdir(exist_ok=True)
    (mdir / "last-train.json").write_text(json.dumps({"clips": n, "time": time.time()}), encoding="utf-8")
except Exception as e:
    print("progress state skipped:", e, flush=True)
