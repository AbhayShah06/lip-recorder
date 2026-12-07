"""Import corrected live captures as training clips.
  python import_live.py [--root PROFILE_DIR]      (honours LIP_PROFILE_DIR)
For each <root>/live-captures/local-only/<stamp>.json with a non-empty corrected_text, copy <stamp>.mp4 into
<root>/dataset/local-only/clips/ and append a manifest row (same fields as label.mjs). Idempotent; atomic manifest write."""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

TAG = "local-only"


def split_of(cid):  # same rule as label.mjs splitOf: sha1 first 4 bytes % 100 -> <80 train, <90 val, else test
    n = int.from_bytes(hashlib.sha1(cid.encode()).digest()[:4], "big") % 100
    return "train" if n < 80 else "val" if n < 90 else "test"


def _read_manifest(mf):
    lines, ids = [], set()
    if mf.exists():
        for ln in mf.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if not ln.strip():
                continue
            lines.append(ln)
            try:
                ids.add(json.loads(ln).get("clip_id"))
            except ValueError:
                pass
    return lines, ids


def import_live(root):
    root = Path(root)
    capdir = root / "live-captures" / TAG
    ds = root / "dataset" / TAG
    mf = ds / "manifest.jsonl"
    st = dict(added=0, skipped=0, failed=0)
    if not capdir.is_dir():
        return st
    lines, ids = _read_manifest(mf)
    new_rows, copied = [], []
    for jp in sorted(capdir.glob("*.json")):
        try:
            j = json.loads(jp.read_text(encoding="utf-8-sig"))
            text = " ".join(str(j.get("corrected_text") or "").split())
            if not text:
                continue
            cid = "live-" + jp.stem
            if cid in ids:
                st["skipped"] += 1; continue
            src = jp.with_suffix(".mp4")
            if not src.is_file() or src.stat().st_size == 0:
                raise ValueError("missing or empty mp4")
            (ds / "clips").mkdir(parents=True, exist_ok=True)
            dst = ds / "clips" / f"{cid}.mp4"
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, tmp); os.replace(tmp, dst); copied.append(dst)
            fps = float(j.get("fps") or 25) or 25.0
            try:
                import cv2
                cap = cv2.VideoCapture(str(src)); n = cap.get(cv2.CAP_PROP_FRAME_COUNT); f2 = cap.get(cv2.CAP_PROP_FPS); cap.release()
                dur = n / f2 if n > 0 and f2 > 0 else 0.0
            except Exception:
                dur = 0.0
            new_rows.append(dict(clip_id=cid, clip=f"clips/{cid}.mp4", take_id=cid, take_type="spoken-scripted", tag=TAG,
                                 text=text, duration=round(dur, 3), source="live-corrected", approved=True, split=split_of(cid)))
            ids.add(cid)
        except Exception as e:
            st["failed"] += 1
            print(f"[import_live] {jp.name}: {e}", flush=True)
    if new_rows:
        ds.mkdir(parents=True, exist_ok=True)
        out = lines + [json.dumps(r) for r in new_rows]
        tmp = mf.with_name(mf.name + f".{os.getpid()}.tmp")
        try:
            tmp.write_text("\n".join(out) + "\n", encoding="utf-8"); os.replace(tmp, mf)
        except Exception:
            tmp.unlink(missing_ok=True)
            for d in copied: d.unlink(missing_ok=True)
            raise
        st["added"] = len(new_rows)
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("LIP_PROFILE_DIR") or str(Path(__file__).resolve().parent.parent / "profiles"))
    a = ap.parse_args()
    st = import_live(a.root)
    print(f"import_live: {st['added']} added, {st['skipped']} already imported, {st['failed']} failed", flush=True)


if __name__ == "__main__":
    main()
