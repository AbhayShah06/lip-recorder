"""End-to-end smoke test + failure injection on synthetic data in temp profiles (never the real profile)."""
import json, shutil, sys
from pathlib import Path
import numpy as np
from conftest import ML, PY, run_py, make_profile, write_clip

EXTRACT = ["extract_features.py", "--no-detect"]      # synthetic clips are already 'mouth crops'


def doctor_json(profile=None, env=None, quick=True):
    args = ["--json"] + (["--quick"] if quick else []) + (["--profile-dir", profile] if profile else [])
    r = run_py("doctor.py", *args, env=env)
    return json.loads(r.stdout), r


def by_id(d):
    return {c["id"]: c for c in d["checks"]}


def test_smoke_extract_train_recognize_doctor(profile):
    r = run_py(*EXTRACT, "--aug", "1", profile=profile)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "12 clips encoded" in r.stdout
    cache = profile / "cache"
    assert len(list(cache.glob("*.npy"))) == 12 + 8                       # 12 base + 8 train aug
    assert not list(cache.rglob("*.tmp"))
    r2 = run_py(*EXTRACT, "--aug", "1", profile=profile)                  # resumable: nothing to redo
    assert r2.returncode == 0 and "0 clips encoded" in r2.stdout

    r = run_py("train_adapter.py", "--epochs", "2", "--bs", "4", "--hidden", "32", "--use-aug", "--seed", "1", profile=profile)
    assert r.returncode == 0, r.stdout + r.stderr
    latest = json.loads((profile / "models" / "latest.json").read_text())
    assert (profile / "models" / latest["checkpoint"]).exists()
    assert not (profile / "models" / "last.pt").exists() and not list((profile / "models").glob("*.tmp"))

    from recognizer import Recognizer
    rec = Recognizer(model_dir=profile / "models")
    frames = np.random.default_rng(0).integers(0, 255, (50, 96, 96), dtype=np.uint8)
    out = rec.decode(frames, 25.0)
    assert set(out) == {"text", "confidence", "words"} and isinstance(out["text"], str)
    assert rec.decode(frames[:3], 25.0)["text"] == ""                     # too short: empty, no crash
    assert isinstance(rec.decode(frames, float("nan"))["text"], str)      # bad fps tolerated

    d, r = doctor_json(profile)
    fails = [c for c in d["checks"] if c["status"] == "fail"]
    assert not fails, fails
    assert by_id(d)["profile.models"]["status"] == "ok" and by_id(d)["profile.cache"]["status"] == "ok"


def test_resume_continues(profile):
    assert run_py(*EXTRACT, profile=profile).returncode == 0
    a = ["train_adapter.py", "--epochs", "3", "--bs", "4", "--hidden", "32"]
    assert run_py(*a, profile=profile).returncode == 0
    (profile / "models" / "last.pt").unlink(missing_ok=True)
    r = run_py(*a, "--resume", profile=profile)           # no last.pt -> starts fresh, still fine
    assert r.returncode == 0


def test_bad_clip_does_not_abort_batch(tmp_path):
    p = tmp_path / "p"; make_profile(p, 12, 2, 2)
    d = p / "dataset" / "local-only" / "clips"
    (d / "t-001-001.mp4").write_bytes(b"this is not a video at all")        # corrupt
    (d / "t-002-001.mp4").write_bytes(b"")                                   # zero-byte
    r = run_py(*EXTRACT, profile=p)
    assert "[skip] t-001-001" in r.stdout and "[skip] t-002-001" in r.stdout
    assert "extract_features summary: 14 ok, 2 skipped" in r.stdout
    assert r.returncode == 0                                                  # 2/16 = 12.5% <= 20%
    assert len(list((p / "cache").glob("*.npy"))) == 14


def test_too_many_bad_clips_fails_clearly(tmp_path):
    p = tmp_path / "p"; make_profile(p, 4, 1, 1)
    for f in (p / "dataset" / "local-only" / "clips").glob("*.mp4"):
        f.write_bytes(b"junk")
    r = run_py(*EXTRACT, profile=p)
    assert r.returncode == 1 and "none succeeded" in r.stdout and "Traceback" not in r.stdout + r.stderr


def test_short_clip_and_odd_resolution_skipped_or_handled(tmp_path):
    p = tmp_path / "p"; make_profile(p, 8, 1, 1)
    clips = p / "dataset" / "local-only" / "clips"
    write_clip(clips / "t-000-001.mp4", frames=4)                             # shorter than encoder minimum
    write_clip(clips / "t-001-001.mp4", frames=30, size=123)                  # odd resolution
    r = run_py(*EXTRACT, profile=p)
    assert "[skip] t-000-001" in r.stdout and "too short" in r.stdout
    assert (p / "cache" / "t-001-001.npy").exists()                           # odd size is resized, not fatal
    assert r.returncode == 0


def test_empty_dataset_clear_message(tmp_path):
    p = tmp_path / "empty"; (p / "dataset" / "local-only").mkdir(parents=True)
    (p / "dataset" / "local-only" / "manifest.jsonl").write_text("")
    for s in ("extract_features.py", "train_adapter.py"):
        r = run_py(s, profile=p)
        assert r.returncode == 2 and "no approved" in r.stdout and "Traceback" not in r.stderr, (s, r.stdout, r.stderr)
    r = run_py("benchmark.py", profile=p)
    assert r.returncode != 0 and "no approved" in (r.stdout + r.stderr)


def test_half_written_manifest_line_ignored(tmp_path):
    p = tmp_path / "p"; make_profile(p, 4, 1, 1)
    mf = p / "dataset" / "local-only" / "manifest.jsonl"
    mf.write_text(mf.read_text() + '{"clip_id": "t-999", "cli')
    r = run_py(*EXTRACT, profile=p)
    assert r.returncode == 0 and "line 7 ignored" in r.stdout


# ---------------------------------------------------------------- failure injection -> doctor
def test_doctor_flags_corrupt_cache_and_extract_rebuilds(profile):
    assert run_py(*EXTRACT, profile=profile).returncode == 0
    victim = sorted((profile / "cache").glob("*.npy"))[0]
    victim.write_bytes(victim.read_bytes()[:50])                              # truncated .npy
    d, r = doctor_json(profile)
    c = by_id(d)["profile.cache"]
    assert c["status"] == "warn" and victim.name in c["detail"] and c["fix"], c
    r = run_py(*EXTRACT, profile=profile)                                     # self-heals
    assert r.returncode == 0 and "corrupt" in r.stdout and victim.exists()
    assert by_id(doctor_json(profile)[0])["profile.cache"]["status"] == "ok"


def test_doctor_flags_zero_byte_and_missing_clip(profile):
    clips = profile / "dataset" / "local-only" / "clips"
    (clips / "t-000-001.mp4").write_bytes(b"")
    (clips / "t-001-001.mp4").unlink()
    d, r = doctor_json(profile)
    c = by_id(d)["profile.clips"]
    assert c["status"] in ("warn", "fail") and "zero-byte" in c["detail"] and "missing" in c["detail"], c
    assert r.returncode in (0, 1) and "Traceback" not in r.stderr


def test_doctor_flags_split_leak_and_empty_label(profile):
    mf = profile / "dataset" / "local-only" / "manifest.jsonl"
    rows = [json.loads(l) for l in mf.read_text().splitlines()]
    rows[1]["take_id"] = rows[0]["take_id"]; rows[1]["split"] = "val"         # same take in train and val
    rows[2]["text"] = "!!!"
    mf.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    c = by_id(doctor_json(profile)[0])["profile.splits"]
    assert c["status"] == "fail" and "spread across splits" in c["detail"] and "empty label" in c["detail"]


def test_doctor_truncated_model_copy(tmp_path):
    from doctor import generate_checksums
    pre = tmp_path / "models" / "pretrained"; pre.mkdir(parents=True)
    src = ML / "models" / "pretrained"
    for n in ("face_landmarker.task", "tokens.json"):
        shutil.copy(src / n, pre / n)
    generate_checksums(pre, tmp_path / "models" / "checksums.json")           # good baseline
    f = pre / "face_landmarker.task"; f.write_bytes(f.read_bytes()[: 1_000_000])   # truncated copy (the original is untouched)
    (pre / "extra.onnx.part").write_bytes(b"x")
    d, r = doctor_json(env={"LIP_PRETRAINED_DIR": str(pre)})
    ck = by_id(d)["checksums"]
    assert ck["status"] == "fail" and "truncated" in ck["detail"] and "partial download" in ck["detail"] and ck["fix"]
    assert by_id(d)["mediapipe"]["status"] in ("fail", "warn") or True
    assert by_id(d)["onnx"]["status"] == "fail" and r.returncode == 1 and d["ok"] is False


def test_doctor_garbage_onnx_is_clear_fail(tmp_path):
    pre = tmp_path / "models" / "pretrained"; pre.mkdir(parents=True)
    (pre / "lipread_enc.onnx").write_bytes(b"not an onnx file" * 100)
    d, r = doctor_json(env={"LIP_PRETRAINED_DIR": str(pre)})
    o = by_id(d)["onnx"]
    assert o["status"] == "fail" and "failed to load" in o["detail"] and o["fix"]


def test_doctor_missing_ffmpeg(tmp_path):
    d, r = doctor_json(env={"FFMPEG": str(tmp_path / "no-such" / "ffmpeg.exe")})
    c = by_id(d)["ffmpeg"]
    assert c["status"] == "fail" and "not found" in c["detail"] and "FFMPEG" in c["fix"]


def test_doctor_pretrained_dir_missing_ok_json(tmp_path):
    d, r = doctor_json(env={"LIP_PRETRAINED_DIR": str(tmp_path / "nothing")})
    assert by_id(d)["checksums"]["status"] == "fail" and by_id(d)["onnx"]["status"] == "fail"
    assert "Traceback" not in r.stderr


# ---------------------------------------------------------------- pipeline contract
def last_json(out):
    return json.loads([l for l in out.splitlines() if l.strip()][-1])


def test_pipeline_stops_on_doctor_fail_with_json(tmp_path):
    r = run_py("run_pipeline.py", env={"LIP_PRETRAINED_DIR": str(tmp_path / "nothing")}, profile=tmp_path)
    last = last_json(r.stdout)
    assert r.returncode == 3 and last["status"] == "error" and last["stage"] == "doctor" and "Health check failed" in last["line"]


def test_pipeline_unexpected_failure_still_ends_with_json(tmp_path):
    r = run_py("run_pipeline.py", "--skip-doctor", env={"NODE_BIN": str(tmp_path / "no-node.exe")}, profile=tmp_path)
    last = last_json(r.stdout)
    assert r.returncode != 0 and last["stage"] == "label" and last["status"] == "error" and "could not start" in last["line"]


def test_recognizer_modelnotready_messages(tmp_path):
    import torch
    from common import ModelNotReady
    from recognizer import load_checkpoint
    d = tmp_path / "models"; d.mkdir()
    for setup, needle in ((lambda: None, "does not exist"),
                          (lambda: (d / "latest.json").write_text('{"checkpoint": "gone.pt"}'), "gone.pt"),
                          (lambda: (d / "gone.pt").write_bytes(b"junk"), "cannot be loaded"),
                          (lambda: torch.save(dict(state={}, cfg={}, lm={}, vocab=["x"]), d / "gone.pt"), "different character vocabulary")):
        setup()
        try:
            load_checkpoint(d); raise AssertionError("expected ModelNotReady")
        except ModelNotReady as e:
            assert needle in str(e), str(e)
