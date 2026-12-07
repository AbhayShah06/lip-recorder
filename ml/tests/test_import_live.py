import json
from conftest import run_py, write_clip, make_profile
import dataset


def _cap(root, stamp, corrected, mp4=True):
    d = root / "live-captures" / "local-only"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{stamp}.json").write_text(json.dumps(dict(text="x", confidence=0.5, corrected_text=corrected, typed=False, fps=25)))
    if mp4:
        write_clip(d / f"{stamp}.mp4", frames=10)


def test_import_live(tmp_path):
    root = tmp_path / "prof"; make_profile(root, 2, 0, 0)
    _cap(root, "20260101-000001-001", "open the report")
    _cap(root, "20260101-000002-001", "")                       # not corrected: ignored
    _cap(root, "20260101-000003-001", "call the team", mp4=False)  # broken: isolated
    r = run_py("import_live.py", profile=root, timeout=60)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in (root / "dataset/local-only/manifest.jsonl").read_text().splitlines()]
    live = [x for x in rows if x["source"] == "live-corrected"] if all("source" in x for x in rows) else [x for x in rows if x.get("source") == "live-corrected"]
    assert len(rows) == 3 and len(live) == 1
    assert live[0]["approved"] and live[0]["text"] == "open the report" and live[0]["split"] in ("train", "val", "test")
    assert (root / "dataset/local-only/clips" / (live[0]["clip_id"] + ".mp4")).is_file()
    run_py("import_live.py", profile=root, timeout=60)           # idempotent
    assert len((root / "dataset/local-only/manifest.jsonl").read_text().splitlines()) == 3
    assert any(c["clip_id"] == live[0]["clip_id"] for c in dataset.load_clips(root))
