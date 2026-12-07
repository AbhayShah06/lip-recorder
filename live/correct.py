"""Fix the text of a saved live capture so it can feed training.

  python correct.py --list              # show captures without a correction
  python correct.py                     # interactive: review each uncorrected capture
  python correct.py <id> "right text"   # set a correction directly
  python correct.py --dir <captures/local-only> <id> "right text"   # profile-specific folder (used by the app)

Without --dir the folder is $LIP_LIVE_CAPTURES (if set) or live/captures/local-only.
"""
import glob
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = os.environ.get("LIP_LIVE_CAPTURES") or os.path.join(HERE, "captures", "local-only")
ID_RE = re.compile(r"^\d{8}-\d{6}-\d{6}$")
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def items(capture_dir=CAP):
    for p in sorted(glob.glob(os.path.join(capture_dir, "*.json"))):
        with open(p, "r", encoding="utf-8") as f:
            yield p, json.load(f)


def set_correction(json_path, text):
    text = _CTRL.sub(" ", text or "")
    text = " ".join(text.split())[:300]
    with open(json_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    m["corrected_text"] = text
    m["tag"] = "local-only"
    d = os.path.dirname(json_path)
    fd, tmp = tempfile.mkstemp(prefix=".fix-", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        os.replace(tmp, json_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv, capture_dir=CAP):
    argv = list(argv)
    if argv[:1] == ["--dir"] and len(argv) >= 2:
        capture_dir, argv = argv[1], argv[2:]
    if len(argv) >= 2 and argv[0] != "--list":
        cid = os.path.basename(argv[0]).replace(".json", "")
        if not ID_RE.match(cid):
            print("bad capture id", file=sys.stderr)
            return 2
        p = os.path.join(capture_dir, cid + ".json")
        if not os.path.isfile(p):
            print("capture not found", file=sys.stderr)
            return 3
        set_correction(p, " ".join(argv[1:]))
        print("saved", p)
        return 0
    todo = [(p, m) for p, m in items(capture_dir) if m.get("corrected_text") is None]
    if argv[:1] == ["--list"]:
        for p, m in todo:
            print(os.path.basename(p)[:-5], "|", m["text"], "| conf %.2f" % m["confidence"])
        print(len(todo), "uncorrected")
        return 0
    for p, m in todo:
        print("\n%s\n  heard: %s" % (os.path.basename(p), m["text"]))
        ans = input("  correct text (Enter=keep as correct, s=skip, q=quit): ").strip()
        if ans == "q":
            break
        if ans == "s":
            continue
        set_correction(p, ans or m["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
