import queue
import time

from config import load
from engine import Engine
from make_fake_video import make


class _BusyJobs:
    def empty(self):
        return False

    def get(self, timeout=0):
        time.sleep(timeout)
        raise queue.Empty


def _engine(tmp_path, partials, results, **over):
    vid = str(tmp_path / "f.mp4")
    make(vid, segments=((1.5, 6.5),), total=9.0)
    cfg = load()
    cfg["motion_threshold"] = 1.0
    cfg.update(over)
    return Engine(cfg, fake_video=vid, force_demo=True, dry_run=True, capture_dir=str(tmp_path / "caps"),
                  on_result=results.append, on_partial=partials.append)


def _slow(eng, delay, state):
    orig = eng.recognizer.decode

    def decode(mouth, fps):
        state["running"] += 1
        state["max"] = max(state["max"], state["running"])
        try:
            time.sleep(delay)
            return orig(mouth, fps)
        finally:
            state["running"] -= 1
    eng.recognizer = type("R", (), {"decode": staticmethod(decode)})()


def _wait(pred, timeout=25):
    t0 = time.time()
    while time.time() - t0 < timeout and not pred():
        time.sleep(0.1)


def test_partials_emitted_never_typed_and_never_overlap(tmp_path):
    partials, results = [], []
    eng = _engine(tmp_path, partials, results, preview_every_s=0.3)
    st = {"running": 0, "max": 0}
    _slow(eng, 0.7, st)
    eng.start()
    _wait(lambda: results)
    eng.stop()
    assert results, "no final"
    assert partials, "no partial preview"
    assert st["max"] == 1, "decodes overlapped"
    assert all(p["text"] for p in partials)
    # only the final result may be typed
    typed = [a for a in eng.typer.typed_log if a[0] == "type"]
    got = " ".join("".join(a[1] for a in typed).split())
    want = " ".join(" ".join(r["text"] for r in results if r["typed"]).split())
    assert got == want


def test_preview_flag_off(tmp_path):
    partials, results = [], []
    eng = _engine(tmp_path, partials, results, live_preview=False)
    eng.start()
    _wait(lambda: results)
    eng.stop()
    assert results and partials == []


def test_slow_decode_skips_partials_and_final_not_delayed(tmp_path):
    partials, results = [], []
    eng = _engine(tmp_path, partials, results, preview_every_s=0.3, preview_max_decode_s=0.1)
    eng._last_decode_s = 9.0   # looks too slow for previews
    eng.start()
    _wait(lambda: results)
    eng.stop()
    assert results and partials == []


def test_short_or_failing_partial_does_not_crash(tmp_path):
    partials, results = [], []
    eng = _engine(tmp_path, partials, results)
    eng.listening = True
    assert eng._run_partial(eng._gen, [], 30.0) is None
    assert eng._run_partial(eng._gen, [(0, None)] * 3, 30.0) is None
    eng.crop_fn = lambda f: (_ for _ in ()).throw(RuntimeError("boom"))
    assert eng._run_partial(eng._gen, [(0, None)] * 20, 30.0) is None
    assert eng._decode_busy is False and not partials


def test_stale_partial_dropped(tmp_path):
    partials, results = [], []
    eng = _engine(tmp_path, partials, results)
    eng.listening = True
    eng.crop_fn = lambda f: f
    old = eng._gen
    eng.recognizer = type("R", (), {"decode": staticmethod(lambda m, fps: {"text": "x", "confidence": 1.0})})()
    eng._gen += 1                    # phrase ended
    assert eng._run_partial(old, [(0, None)] * 20, 30.0) is None
    eng.jobs = _BusyJobs()   # a final is waiting
    assert eng._run_partial(eng._gen, [(0, None)] * 20, 30.0) is None
    assert partials == []
