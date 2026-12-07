"""Read one recorded clip with the live model and print ONE JSON line. Nothing is filtered: every result is shown.
  python test_clip.py <video> ; env LIP_PROFILE_DIR selects the profile (its models/ are used)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import model as M


def main(path):
    prof = os.environ.get("LIP_PROFILE_DIR") or None
    ld = M.load(profile_dir=prof)
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1 < fps < 120): fps = 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    if len(frames) < 12:
        print(json.dumps(dict(ok=False, error="The clip is too short or could not be read."))); return 0
    step = int(fps * 8); parts = []
    for i in range(0, len(frames), step):
        seg = frames[i:i + step + int(fps * 0.5)]
        if len(seg) < 12: continue
        try:
            mouth = ld.crop(seg)
        except Exception as e:
            parts.append(dict(t=round(i / fps, 1), text="", confidence=0.0, note="no face found")); continue
        r = ld.decode(mouth, fps)
        parts.append(dict(t=round(i / fps, 1), text=r.get("text", ""), confidence=round(float(r.get("confidence", 0)), 3)))
    print(json.dumps(dict(ok=True, mode=ld.mode, seconds=round(len(frames) / fps, 1), parts=parts,
                          text=" ".join(p["text"] for p in parts if p["text"]).strip())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
