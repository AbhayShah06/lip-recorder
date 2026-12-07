"""Transcribe silent-lip videos dropped in inbox/ (used by the app's Inbox tab).

  python transcribe_inbox.py --input ..\\inbox --output ..\\inbox\\transcripts [--force]

Uses your trained adapter if ml/models/latest.json exists, otherwise the zero-shot pretrained
Auto-AVSR model (expect rough text until you have trained on your own footage).
Emits JSON lines on stdout: {"file","status":"start|progress|done|error","pct","text","mode"}.
Writes <name>.txt and <name>.json (segments with start/end seconds) to the output folder.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
TARGET_S, SLACK_S = 8.0, 1.5      # aim for ~8 s segments, cut at the stillest mouth frame within +-1.5 s


def emit(**kw):
    print(json.dumps(kw), flush=True)


def cut_points(crops, fps):
    """Pick segment boundaries at low mouth motion so words aren't split."""
    n = len(crops)
    if n <= (TARGET_S + SLACK_S) * fps:
        return [0, n]
    motion = np.abs(np.diff(crops.astype(np.int16), axis=0)).mean(axis=(1, 2))
    motion = np.convolve(motion, np.ones(5) / 5, mode="same")
    cuts, pos = [0], 0
    while n - pos > (TARGET_S + SLACK_S) * fps:
        lo, hi = int(pos + (TARGET_S - SLACK_S) * fps), int(pos + (TARGET_S + SLACK_S) * fps)
        pos = lo + int(np.argmin(motion[lo:hi]))
        cuts.append(pos)
    cuts.append(n)
    return cuts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    src, dst = Path(a.input), Path(a.output)
    if not src.is_dir():
        emit(status="error", file="", text=f"Input folder not found: {src}")
        sys.exit(2)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    todo = [p for p in files if a.force or not (dst / (p.stem + ".txt")).exists()
            or (dst / (p.stem + ".txt")).stat().st_mtime < p.stat().st_mtime]
    if not todo:
        emit(status="idle", text="Nothing new to transcribe."); return

    try:
        from common import ENC_FPS, ModelNotReady, read_json, ML, MODELS, BatchStats, MIN_FRAMES, atomic_write, atomic_json
        import mouth
        from encoder import Encoder, resample
        trained = (MODELS / "latest.json").exists()
        if trained:
            from recognizer import Recognizer
            rec, enc, mode = Recognizer(), None, "personal"
        else:
            rec, enc, mode = None, Encoder(), "zero-shot"
    except Exception as e:            # missing venv packages, missing ONNX, etc. (ModelNotReady text says what is missing)
        emit(status="error", file="", text=f"Model not ready: {e}")
        sys.exit(2)

    st = BatchStats("transcribe_inbox", 0.2)
    for p in todo:
        emit(file=p.name, status="start", pct=0, mode=mode)
        try:
            crops, valid, fps = mouth.crop_video(str(p), 96, a.scale, return_valid=True, return_fps=True)
            if len(crops) < MIN_FRAMES or not len(valid) or float(np.mean(valid)) < 0.5:
                raise RuntimeError("No clear face/mouth found in this video (check lighting and framing).")
            crops = resample(crops, fps)
            cuts = cut_points(crops, ENC_FPS)
            segs, t0, bad = [], time.time(), 0
            for i in range(len(cuts) - 1):
                seg = crops[cuts[i]:cuts[i + 1]]
                if len(seg) < MIN_FRAMES:
                    continue
                try:                               # one bad segment must not lose the whole video
                    if rec is not None:
                        r = rec.decode(seg, ENC_FPS); text, conf = r["text"], r["confidence"]
                    else:
                        _, lp = enc.encode(seg, want_logp=True); text, conf = enc.greedy_text(lp), None
                    text = " ".join(text.split())
                    if text:
                        segs.append({"start": round(cuts[i] / ENC_FPS, 2), "end": round(cuts[i + 1] / ENC_FPS, 2),
                                     "text": text, "confidence": conf})
                except Exception as e:
                    bad += 1
                    emit(file=p.name, status="progress", pct=round(100 * (i + 1) / (len(cuts) - 1)), mode=mode,
                         text=f"[skip] segment {i}: {type(e).__name__}: {e}")
                    continue
                emit(file=p.name, status="progress", pct=round(100 * (i + 1) / (len(cuts) - 1)), mode=mode)
            if bad and bad == len(cuts) - 1:
                raise RuntimeError("every segment of this video failed to decode")
            full = " ".join(s["text"] for s in segs)
            # json first, txt last: the .txt is what marks the file as done, so a crash in between just redoes it
            atomic_json(dst / (p.stem + ".json"),
                        {"file": p.name, "mode": mode, "segments": segs, "seconds": round(time.time() - t0, 1),
                         "segments_failed": bad})
            atomic_write(dst / (p.stem + ".txt"), full + "\n")
            st.good()
            emit(file=p.name, status="done", pct=100, text=full, mode=mode)
        except Exception as e:
            st.skip(p.name, f"{type(e).__name__}: {e}")
            emit(file=p.name, status="error", text=str(e))
    code = st.finish()
    if code:
        sys.exit(code)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:        # never a bare traceback on stdout: the app parses JSON lines
        emit(status="error", file="", text=f"Unexpected error: {type(e).__name__}: {e}")
        sys.exit(1)
