import json
import os
import time

from config import load
from engine import Engine
from make_fake_video import make


def test_fake_video_end_to_end_demo(tmp_path):
    vid = str(tmp_path / "f.mp4")
    make(vid, segments=((1.5, 4.0),), total=7.0)
    cfg = load()
    cfg["motion_threshold"] = 1.0
    results = []
    eng = Engine(cfg, fake_video=vid, force_demo=True, dry_run=True,
                 capture_dir=str(tmp_path / "caps"), on_result=results.append)
    assert eng.demo and eng.start()
    t0 = time.time()
    while time.time() - t0 < 15 and not results:
        time.sleep(0.1)
    eng.stop()
    assert results, "no phrase decoded"
    assert results[0]["typed"] and results[0]["latency"] < 10
    assert any(a[0] == "type" for a in eng.typer.typed_log)
    assert not eng.cap.running  # camera/source released after stop
    d = tmp_path / "caps" / "local-only"
    js = list(d.glob("*.json"))
    assert js and list(d.glob("*.mp4"))
    meta = json.loads(js[0].read_text())
    assert meta["tag"] == "local-only" and meta["corrected_text"] is None


def test_low_confidence_not_typed(tmp_path):
    vid = str(tmp_path / "f.mp4")
    make(vid, segments=((1.5, 4.0),), total=7.0)
    cfg = load()
    cfg["motion_threshold"] = 1.0
    cfg["confidence_threshold"] = 0.99
    results = []
    eng = Engine(cfg, fake_video=vid, force_demo=True, dry_run=True,
                 capture_dir=str(tmp_path / "caps"), on_result=results.append)
    eng.start()
    t0 = time.time()
    while time.time() - t0 < 15 and not results:
        time.sleep(0.1)
    eng.stop()
    assert results and not results[0]["typed"] and eng.typer.typed_log == []


def test_kill_latches_and_blocks(tmp_path):
    cfg = load()
    eng = Engine(cfg, force_demo=True, dry_run=True, capture_dir=str(tmp_path))
    eng.kill()
    assert eng.state() == "KILLED" and not eng.listening
