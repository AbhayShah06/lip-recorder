import json, hashlib, os
import numpy as np, pytest, torch
from conftest import run_py, make_profile
import common, doctor
from adapter import Adapter
import train_adapter as ta


# ---------------------------------------------------------------- checksums
def _entry(p):
    b = p.read_bytes()
    return dict(sha256=hashlib.sha256(b).hexdigest(), size=len(b))


def test_checksum_good_truncated_wrong_missing_zero(tmp_path):
    f = tmp_path / "m.bin"; f.write_bytes(os.urandom(5000))
    e = _entry(f)
    assert doctor.verify_file(f, e)[0] == "ok"
    f.write_bytes(f.read_bytes()[:4000])
    st, d = doctor.verify_file(f, e); assert st == "fail" and "truncated" in d
    f.write_bytes(os.urandom(5000))                       # same size, different content
    st, d = doctor.verify_file(f, e); assert st == "fail" and "SHA-256 mismatch" in d
    assert doctor.verify_file(tmp_path / "nope.bin", e) == ("fail", "missing")
    f.write_bytes(b"")
    st, d = doctor.verify_file(f, e); assert st == "fail" and "zero-byte" in d


def test_verified_cache_skips_hash_only_when_unchanged(tmp_path):
    f = tmp_path / "m.bin"; f.write_bytes(b"x" * 100); e = _entry(f); cache = {}
    assert doctor.verify_file(f, e, quick=True, verified_cache=cache)[1].startswith("size + SHA")
    assert "verified earlier" in doctor.verify_file(f, e, quick=True, verified_cache=cache)[1]
    f.write_bytes(b"y" * 100)                              # same size, new content -> must re-hash and fail
    os.utime(f, ns=(1, 1))
    assert doctor.verify_file(f, e, quick=True, verified_cache=cache)[0] == "fail"


def test_generate_checksums_ignores_part_files(tmp_path):
    pre = tmp_path / "pretrained"; pre.mkdir()
    (pre / "a.onnx").write_bytes(b"1234"); (pre / "b.part").write_bytes(b"zz")
    files = doctor.generate_checksums(pre, tmp_path / "checksums.json")
    assert list(files) == ["a.onnx"] and files["a.onnx"]["size"] == 4


# ---------------------------------------------------------------- atomic writes / cache
def test_atomic_write_never_leaves_partial(tmp_path):
    p = tmp_path / "latest.json"
    common.atomic_json(p, {"v": 1})

    def boom(f):
        f.write(b"partial"); raise RuntimeError("crash mid-write")
    with pytest.raises(RuntimeError):
        common.atomic_save(p, boom)
    assert json.loads(p.read_text())["v"] == 1             # old content intact
    assert [x.name for x in tmp_path.iterdir()] == ["latest.json"]   # no .tmp litter


def test_corrupt_cache_entry_deleted_not_crash(tmp_path):
    good = tmp_path / "g.npy"; np.save(good, np.ones((10, 768), np.float16))
    assert common.load_feat(good).shape == (10, 768)
    bad = tmp_path / "b.npy"; bad.write_bytes(b"\x93NUMPY garbage")
    assert common.load_feat(bad) is None and not bad.exists()
    nan = tmp_path / "n.npy"; np.save(nan, np.full((10, 768), np.nan, np.float32))
    assert common.load_feat(nan) is None and not nan.exists()
    wrong = tmp_path / "w.npy"; np.save(wrong, np.ones((10, 5), np.float32))
    assert common.load_feat(wrong) is None


# ---------------------------------------------------------------- training guards
def test_nan_guard_skips_batch_and_keeps_weights_finite():
    torch.manual_seed(0)
    m = Adapter(hidden=16); opt = torch.optim.AdamW(m.parameters(), 1e-3); ctc = torch.nn.CTCLoss(zero_infinity=True)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    X = torch.randn(2, 20, 768); X[0, 3] = float("nan")
    ys = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
    loss, status = ta.train_step(m, opt, ctc, X, torch.tensor([20, 20]), ys, torch.ones(2))
    assert loss is None and status in ("nan_loss", "nan_grad")
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())     # nothing was applied
    X = torch.randn(2, 20, 768)
    loss, status = ta.train_step(m, opt, ctc, X, torch.tensor([20, 20]), ys, torch.ones(2))
    assert status == "ok" and np.isfinite(loss) and ta.weights_finite(m)


def test_ctc_length_guard(tmp_path):
    assert ta.ctc_min_frames([1, 1, 2]) == 4               # repeated label needs a blank between
    np.save(tmp_path / "short.npy", np.random.randn(8, 768).astype(np.float16))    # -> 16 output frames
    np.save(tmp_path / "okc.npy", np.random.randn(20, 768).astype(np.float16))
    clips = [dict(clip_id="short", text="this sentence has way more than sixteen characters in it", kind="silent"),
             dict(clip_id="okc", text="hello", kind="silent")]
    st = common.BatchStats("t")
    items = ta.load_split(clips, tmp_path, False, st)
    assert [i["c"]["clip_id"] for i in items] == ["okc"]
    assert st.skipped and st.skipped[0][0] == "short" and "CTC input too short" in st.skipped[0][1]


def test_variable_length_padding():
    items = [dict(feats=[np.random.randn(n, 768).astype(np.float16)], tgt=[1, 2], kind="silent") for n in (9, 31)]
    X, lens, ys, w = ta.batchify(items, True, 2.0)
    assert X.shape == (2, 31, 768) and lens.tolist() == [9, 31] and w.tolist() == [2.0, 2.0]


def test_batchstats_thresholds():
    s = common.BatchStats("x")
    for _ in range(8): s.good()
    s.skip("a", "r"); s.skip("b", "r")
    assert s.exit_code() == 0                              # exactly 20% is tolerated
    s.skip("c", "r"); assert s.exit_code() == 1
    z = common.BatchStats("x"); z.skip("a", "r"); assert z.exit_code() == 1      # none succeeded
    assert common.BatchStats("x").exit_code() == 0


def test_fps_and_resample_edge_cases():
    import mouth
    from encoder import resample
    for bad in (0, float("nan"), -5, 1e9, None):
        assert mouth.sane_fps(bad) == 30.0
    c = np.zeros((30, 96, 96), np.uint8)
    assert len(resample(c, float("nan"))) > 0 and len(resample(c, 0)) > 0
    assert len(resample(c[:0], 30)) == 0


# ---------------------------------------------------------------- doctor JSON contract
def test_doctor_json_schema(tmp_path):
    prof = tmp_path / "p"; make_profile(prof, 3, 1, 1)
    r = run_py("doctor.py", "--json", "--quick", "--profile-dir", prof)
    assert r.stdout.strip().count("\n") == 0, "stdout must be exactly one JSON line"
    d = json.loads(r.stdout)
    assert set(d) >= {"ok", "checks", "elapsed"} and isinstance(d["ok"], bool) and isinstance(d["elapsed"], (int, float))
    for c in d["checks"]:
        assert {"id", "title", "status", "detail", "fix"} <= set(c) and c["status"] in ("ok", "warn", "fail")
    ids = {c["id"] for c in d["checks"]}
    assert {"python", "venv", "packages", "checksums", "onnx", "mediapipe", "torch", "ffmpeg", "system",
            "profile.manifest", "profile.clips", "profile.splits", "profile.cache", "profile.models"} <= ids
    assert d["ok"] == (not any(c["status"] == "fail" for c in d["checks"])) and r.returncode == (0 if d["ok"] else 1)
