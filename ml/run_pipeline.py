"""One-button personalisation: cut + label clips, extract features, train the personal adapter.

  python run_pipeline.py [--aug 2] [--epochs N] [--silent-weight 2.0] [--skip-benchmark]
Honours LIP_PROFILE_DIR (per-person folder). Emits JSON lines on stdout for the app:
  {"stage": "label|benchmark|features|train|done", "status": "start|log|done|error", "line": "...", "pct": 0-100}
Exit code 0 = a model was trained; non-zero = a stage failed (message in the last JSON line).
"""
import argparse, json, os, re, subprocess, sys, threading, time
from pathlib import Path

ML = Path(__file__).resolve().parent
ROOT = ML.parent
NODE = os.environ.get("NODE_BIN", "node")


LAST = {}


def emit(**kw):
    LAST.clear(); LAST.update(kw)
    print(json.dumps(kw), flush=True)


TRANSIENT = re.compile(r"EBUSY|EPERM|EACCES|WinError 32|WinError 5|being used by another process|PermissionError|"
                       r"Text file busy|resource temporarily unavailable|ETIMEDOUT", re.I)
# generous defaults (seconds); override with --timeout-<stage> or env LIP_TIMEOUT_<STAGE>
TIMEOUTS = {"label": 3 * 3600, "benchmark": 2 * 3600, "features": 6 * 3600, "train": 8 * 3600}


class StageFail(Exception):
    def __init__(self, stage, code, msg):
        super().__init__(msg); self.stage, self.code, self.msg = stage, code, msg


def _kill_tree(p):
    try:
        if os.name == "nt":      # by PID (and its children), never by image name
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, timeout=20)
        else:
            p.kill()
    except Exception:
        try: p.kill()
        except Exception: pass


def run_once(stage, cmd, cwd, env, pct_re, timeout):
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", creationflags=0x08000000 if os.name == "nt" else 0)
    timed_out = []
    timer = threading.Timer(timeout, lambda: (timed_out.append(1), _kill_tree(p)))
    timer.daemon = True; timer.start()
    tail = []
    try:
        for line in p.stdout:
            line = line.rstrip()
            if not line:
                continue
            tail = (tail + [line])[-8:]
            pct = None
            if pct_re:
                m = pct_re.search(line)
                if m:
                    pct = int(float(m.group(1)))
            emit(stage=stage, status="log", line=line[:400], **({"pct": pct} if pct is not None else {}))
        code = p.wait()
    finally:
        timer.cancel()
    return code, tail, bool(timed_out)


def run(stage, cmd, cwd, env, pct_re=None, timeout=None, retries=1):
    timeout = timeout or TIMEOUTS.get(stage, 3600)
    emit(stage=stage, status="start", line=" ".join(map(str, cmd)))
    for attempt in range(retries + 1):
        try:
            code, tail, timed_out = run_once(stage, cmd, cwd, env, pct_re, timeout)
        except OSError as e:                      # e.g. node/python not found
            raise StageFail(stage, 127, f"{stage} could not start: {e}. Check that '{cmd[0]}' is installed and on PATH.")
        if timed_out:
            raise StageFail(stage, 124, f"{stage} timed out after {timeout} s and was stopped. Raise --timeout-{stage} if the job is just big.")
        if code == 0:
            emit(stage=stage, status="done", pct=100)
            return
        if attempt < retries and TRANSIENT.search(" ".join(tail)):
            emit(stage=stage, status="log", line=f"{stage}: file in use / transient error, retrying once in 3 s")
            time.sleep(3); continue
        raise StageFail(stage, code, f"{stage} failed (exit {code}). " + " | ".join(tail[-3:]))


def preflight(env, quick_json_path=None):
    """Run `doctor --quick --json`; return the failing checks (list of dicts). Never raises."""
    try:
        r = subprocess.run([sys.executable, str(ML / "doctor.py"), "--quick", "--json"], cwd=ML, env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=300,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        res = json.loads(r.stdout.strip().splitlines()[-1])
        return [c for c in res["checks"] if c["status"] == "fail"], res
    except Exception as e:
        return [dict(id="doctor", title="Doctor", detail=f"could not run the health check: {type(e).__name__}: {e}", fix="Run python ml\doctor.py by hand.")], None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aug", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--silent-weight", type=float, default=2.0)
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--skip-doctor", action="store_true", help="do not run the health check first")
    for st, secs in TIMEOUTS.items():
        ap.add_argument(f"--timeout-{st}", type=int, default=int(os.environ.get(f"LIP_TIMEOUT_{st.upper()}", secs)), help=f"seconds (default {secs})")
    a = ap.parse_args()
    for st in TIMEOUTS:
        TIMEOUTS[st] = getattr(a, f"timeout_{st}")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    py = sys.executable
    t0 = time.time()

    if not a.skip_doctor:
        emit(stage="doctor", status="start", line="Checking the model engine's health")
        fails, _ = preflight(env)
        if fails:
            msg = "; ".join(f"{f['title']}: {f['detail']} Fix: {f.get('fix', '')}" for f in fails[:3])
            emit(stage="doctor", status="error", line=f"Health check failed, nothing was started. {msg}"[:900])
            sys.exit(3)
        emit(stage="doctor", status="done", pct=100)

    run("label", [NODE, "label.mjs"], ROOT, env, re.compile(r"(\d+)%"))
    if not a.skip_benchmark:
        # zero-shot baseline on val/test so the user can see how much personalising helped; never fatal
        try:
            run("benchmark", [py, "benchmark.py", "--splits", "val,test"], ML, env)
        except StageFail:
            emit(stage="benchmark", status="log", line="Baseline skipped (not enough approved validation clips yet).")
    run("features", [py, "extract_features.py", "--aug", str(a.aug)], ML, env, re.compile(r"\((\d+)%\)"))
    cmd = [py, "train_adapter.py", "--silent-weight", str(a.silent_weight), "--use-aug"]
    if a.epochs:
        cmd += ["--epochs", str(a.epochs)]
    run("train", cmd, ML, env, re.compile(r"\|\s*(\d+)%\s*$"))
    emit(stage="done", status="done", pct=100, line=f"Model trained in {round(time.time() - t0)} s")


if __name__ == "__main__":
    try:
        main()
    except StageFail as e:
        emit(stage=e.stage, status="error", line=e.msg[:900])
        sys.exit(e.code or 1)
    except SystemExit as e:
        if e.code not in (0, None) and LAST.get("status") != "error":
            emit(stage=LAST.get("stage", "pipeline"), status="error", line=f"Pipeline stopped (exit {e.code}).")
        raise
    except KeyboardInterrupt:
        emit(stage="pipeline", status="error", line="Cancelled.")
        sys.exit(130)
    except BaseException as e:      # last line must always be JSON; never a bare traceback
        emit(stage="pipeline", status="error", line=f"Unexpected error: {type(e).__name__}: {e}"[:900])
        sys.exit(1)
