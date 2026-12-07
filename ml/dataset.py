"""Manifest reader. Only approved, non-excluded clips; local-only data can never reach a cloud export.

manifest: ROOT/dataset/<tag>/manifest.jsonl  (JSON lines, fields: clip_id, clip, take_id, take_type, tag,
text, duration, source, approved, excluded, split)
"""
import argparse, json
from pathlib import Path
from common import ROOT, ML, kind, DATA_ROOT

DEFAULT_TAGS = "local-only,cloud-safe"
CLOUD_DIR = ML / "cloud_export"


def add_args(ap):
    ap.add_argument("--root", default=str(DATA_ROOT), help="project root containing dataset/")
    ap.add_argument("--include-tags", default=DEFAULT_TAGS, help="comma list of tags to use")
    ap.add_argument("--target", choices=["local", "cloud"], default="local",
                    help="cloud = data leaves this machine; local-only tag is then refused")


def load_clips(root=DATA_ROOT, include_tags=DEFAULT_TAGS, splits=None, target="local", kinds=None):
    """Return list of dicts (adds 'path' absolute and 'kind' spoken|silent)."""
    tags = {t.strip() for t in (include_tags.split(",") if isinstance(include_tags, str) else include_tags) if t.strip()}
    if target == "cloud" and "local-only" in tags:
        raise PermissionError("Refusing: --include-tags contains 'local-only' for a cloud target. "
                              "Private (local-only) data must never be mixed into a cloud export.")
    root = Path(root)
    out, seen = [], set()
    for mf in sorted((root / "dataset").glob("*/manifest.jsonl")):
        try:
            lines = mf.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        except OSError as e:
            print(f"[manifest] cannot read {mf}: {e}", flush=True); continue
        for ln, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                c = json.loads(line)
                if not isinstance(c, dict) or not c.get("clip_id") or not c.get("clip"):
                    raise ValueError("missing clip_id/clip")
            except ValueError as e:      # JSONDecodeError is a ValueError; a half-written last line must not kill the run
                print(f"[manifest] {mf.name} line {ln} ignored: {e}", flush=True); continue
            if not c.get("approved") or c.get("excluded"):
                continue
            if c["clip_id"] in seen:
                print(f"[manifest] duplicate clip_id {c['clip_id']} ignored", flush=True); continue
            seen.add(c["clip_id"])
            if c.get("tag") not in tags:
                continue
            if splits and c.get("split") not in splits:
                continue
            # label.mjs writes clip paths relative to the manifest's own folder (dataset/<tag>/); older layouts used root.
            p = mf.parent / c["clip"]
            c["path"] = str(p if p.exists() else root / c["clip"])
            c["kind"] = kind(c.get("take_type", ""))
            if kinds and c["kind"] not in kinds:
                continue
            out.append(c)
    assert_target_ok(out, target)
    return out


def assert_target_ok(clips, target):
    if target == "cloud" and any(c.get("tag") == "local-only" for c in clips):
        raise PermissionError("local-only clip present in a cloud-target selection")


def guard_path(path, clips):
    """Call before writing any file derived from clips. Blocks local-only data under a cloud export dir."""
    p = Path(path).resolve()
    in_cloud = CLOUD_DIR.resolve() in p.parents or p == CLOUD_DIR.resolve()
    if in_cloud and any(c.get("tag") == "local-only" for c in clips):
        raise PermissionError(f"Refusing to write local-only data under cloud export path {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Summarise usable clips")
    add_args(ap)
    a = ap.parse_args()
    cl = load_clips(a.root, a.include_tags, target=a.target)
    from collections import Counter
    print(len(cl), "usable clips;", f"{sum(float(c.get('duration') or 0) for c in cl)/60:.1f} min")
    print(Counter((c["split"], c["kind"]) for c in cl))
