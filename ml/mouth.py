"""Mouth-region extraction: MediaPipe FaceLandmarker -> smoothed, roll-aligned grayscale crop.

    crop_mouth_frames(frames) -> uint8 [T, S, S]        (frames: list/array of BGR frames)
    crop_video(path)          -> uint8 [T, S, S]
Pass return_valid=True to also get a bool[T] validity flag (face found, or short gap interpolated).
Crop scale is relative to the outer eye-corner distance; tune --scale with --preview on real footage
(the right value for the pretrained encoder is UNVERIFIED).
"""
import argparse
from pathlib import Path
import numpy as np
import cv2
from common import FACE_TASK, MAX_VIDEO_FRAMES

# FaceMesh indices
EYE_R, EYE_L = 33, 263
MOUTH = (61, 291, 13, 14, 0, 17)


def _landmarker(model_path=FACE_TASK):
    from mediapipe.tasks.python import vision, BaseOptions
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} missing. Download face_landmarker.task from "
                                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    return vision.FaceLandmarker.create_from_options(opts)


def _detect(lm, frame_bgr, ts_ms):
    """Return (cx, cy, scale_px, angle_rad) or None."""
    import mediapipe as mp
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), int(ts_ms))
    if not res.face_landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])
    m = pts[list(MOUTH)].mean(0)
    er, el = pts[EYE_R], pts[EYE_L]
    d = el - er
    return np.array([m[0], m[1], np.hypot(*d), np.arctan2(d[1], d[0])])


def _smooth(params, found, win, max_gap):
    """Interpolate gaps, then moving-average. Returns smoothed [T,4] and validity bool[T]."""
    T = len(params)
    valid = found.copy()
    if not found.any():
        return np.zeros((T, 4)), valid
    idx = np.arange(T)
    out = np.stack([np.interp(idx, idx[found], params[found, k]) for k in range(4)], 1)
    # gaps longer than max_gap stay invalid; short interior ones count as valid
    i = 0
    while i < T:
        if not found[i]:
            j = i
            while j < T and not found[j]:
                j += 1
            if j - i <= max_gap and i > 0 and j < T:
                valid[i:j] = True
            i = j
        else:
            i += 1
    if win > 1:
        k = np.ones(win) / win
        pad = win // 2
        for c in range(4):
            x = np.pad(out[:, c], pad, mode="edge")
            out[:, c] = np.convolve(x, k, mode="valid")[:T]
    return out, valid


def _warp(gray, p, size, scale):
    cx, cy, eye, ang = p
    side = max(eye * scale, 8.0)
    s = size / side
    c, sn = np.cos(ang) * s, np.sin(ang) * s
    # rotate by -ang about (cx,cy) so the eye line is horizontal, scale, move centre to output centre
    dy = float(__import__('os').environ.get('LIP_CROP_DY', '0') or 0) * size    # experiment hook: shift the mouth up (+) / down (-) in the crop
    M = np.array([[c, sn, size / 2 - (c * cx + sn * cy)],
                  [-sn, c, size / 2 - dy - (-sn * cx + c * cy)]], np.float32)
    return cv2.warpAffine(gray, M, (size, size), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def crop_mouth_frames(frames, size=96, fps=30.0, scale=1.2, smooth_window=9, max_gap=10,
                      return_valid=False, bgr=True):
    frames = list(frames)
    if not frames:
        z = np.zeros((0, size, size), np.uint8)
        return (z, np.zeros(0, bool)) if return_valid else z
    lm = _landmarker()
    params = np.zeros((len(frames), 4))
    found = np.zeros(len(frames), bool)
    try:
        for i, f in enumerate(frames):
            f = np.asarray(f)
            if f.ndim == 2:
                f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
            elif not bgr:
                f = f[..., ::-1]
            r = _detect(lm, f, i * 1000.0 / fps)
            if r is not None:
                params[i], found[i] = r, True
    finally:
        lm.close()
    sm, valid = _smooth(params, found, smooth_window, max_gap)
    out = np.zeros((len(frames), size, size), np.uint8)
    if found.any():
        for i, f in enumerate(frames):
            f = np.asarray(f)
            g = f if f.ndim == 2 else cv2.cvtColor(f if bgr else f[..., ::-1], cv2.COLOR_BGR2GRAY)
            out[i] = _warp(g, sm[i], size, scale)
    return (out, valid) if return_valid else out


def sane_fps(fps, default=30.0):
    """Broken containers report fps 0 / NaN / 1000; fall back to 30."""
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return default
    return fps if (fps == fps and 1.0 <= fps <= 240.0) else default


def read_video(path, max_frames=None):
    path = str(path)
    if not Path(path).is_file():
        raise IOError(f"video file not found: {path}")
    if Path(path).stat().st_size == 0:
        raise IOError(f"video file is empty (0 bytes): {path}")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video {path} (corrupt or unsupported codec)")
    try:
        fps = sane_fps(cap.get(cv2.CAP_PROP_FPS))
        n_decl = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap_n = max_frames or MAX_VIDEO_FRAMES
        if n_decl == n_decl and n_decl > cap_n:
            raise IOError(f"video too long ({int(n_decl)} frames > {cap_n}); cut it into shorter clips")
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if f is None or f.ndim < 2 or f.shape[0] < 8 or f.shape[1] < 8:
                continue          # degenerate frame
            frames.append(f)
            if len(frames) > cap_n:
                raise IOError(f"video too long (> {cap_n} frames); cut it into shorter clips")
    finally:
        cap.release()
    return frames, fps


def crop_video(path, size=96, scale=1.2, return_valid=False, return_fps=False, **kw):
    frames, fps = read_video(path)
    res = crop_mouth_frames(frames, size=size, fps=fps, scale=scale, return_valid=return_valid, **kw)
    if return_fps:
        return (res if isinstance(res, tuple) else (res,)) + (fps,)
    return res


def load_precropped(path, size=96):
    """For videos that are already mouth crops: just grayscale + resize."""
    frames, fps = read_video(path)
    out = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (size, size)) for f in frames]) if frames \
        else np.zeros((0, size, size), np.uint8)
    return out, np.ones(len(out), bool), fps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Crop mouths from a video; writes <out>.npy and a preview PNG strip.")
    ap.add_argument("video"); ap.add_argument("--out", default="mouth")
    ap.add_argument("--size", type=int, default=96); ap.add_argument("--scale", type=float, default=1.2)
    a = ap.parse_args()
    c, v, fps = crop_video(a.video, a.size, a.scale, return_valid=True, return_fps=True)
    np.save(a.out + ".npy", c)
    sel = c[np.linspace(0, len(c) - 1, min(12, len(c))).astype(int)] if len(c) else c
    if len(sel):
        cv2.imwrite(a.out + "_preview.png", np.hstack(list(sel)))
    print(f"{len(c)} frames @ {fps:.1f} fps, valid {v.mean()*100 if len(v) else 0:.0f}%")
