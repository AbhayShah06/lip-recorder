"""Live worker for the desktop app. JSON lines in (stdin) and out (stdout).
  in : {"cmd": "start"|"stop"|"toggle"|"kill"|"typing"|"quit", "on": bool}
  out: {"ev": "ready|state|status|result|error", ...}
Env: LIP_PROFILE_DIR (profile folder). Typing is OFF until {"cmd":"typing","on":true}; Enter/Tab are never typed."""
import json, os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from engine import Engine

out_lock = threading.Lock()


def emit(**kw):
    with out_lock:
        sys.stdout.write(json.dumps(kw) + "\n"); sys.stdout.flush()


def main():
    prof = os.environ.get("LIP_PROFILE_DIR", "")
    user = C.load_live(prof, create=False) if prof else dict(C.USER_DEFAULTS)
    cfg = {**C.load(), **user}
    cap_dir = os.path.join(prof, "live-captures") if prof and user.get("save_captures", True) else os.path.join(C.HERE, "captures")
    try:
        eng = Engine(cfg, capture_dir=cap_dir, fake_video=os.environ.get("LIP_FAKE_VIDEO") or None, dry_run=True if os.environ.get("LIP_FAKE_VIDEO") else None, profile_dir=prof or None,
                     on_state=lambda s: emit(ev="state", state=s),
                     on_result=lambda r: emit(ev="result", **r),
                     on_partial=lambda r: emit(ev="partial", text=r["text"], confidence=r.get("confidence", 0.0)),
                     on_status=lambda s: emit(ev="status", text=s))
    except Exception as e:
        emit(ev="error", message=getattr(e, "message", str(e)), fix=getattr(e, "fix", ""))
        return 1
    emit(ev="ready", model=eng.model_status, typing=not eng.typer.dry_run)
    for line in sys.stdin:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        c = m.get("cmd")
        if c == "start": eng.start()
        elif c == "stop": eng.stop()
        elif c == "toggle": eng.toggle()
        elif c == "flush": eng.flush()
        elif c == "cancel": eng.cancel()
        elif c == "kill": eng.kill()
        elif c == "typing": eng.set_typing(bool(m.get("on"))); emit(ev="status", text="typing " + ("ON" if m.get("on") else "off (preview only)"))
        elif c == "quit": break
    eng.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
