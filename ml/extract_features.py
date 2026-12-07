"""Run the frozen encoder once per clip and cache features: ml/cache/<clip_id>.npy (+ __augK variants).

Mouth crops are cached too (cache/crops/<clip_id>.npz) so augmentation/re-encoding never re-runs face detection.
  python extract_features.py --aug 2          # 2 augmented variants per clip (train split only)
  python extract_features.py --no-detect      # videos are already mouth crops
"""
import argparse, sys, zlib
import numpy as np
import cv2
from pathlib import Path
from common import ModelNotReady, ML, CACHE, FEAT_DIM, MIN_FRAMES, BatchStats, atomic_npy, atomic_npz, load_feat
import dataset
from encoder import Encoder, resample


def augment(crops, seed, out_size=88):
    """crops uint8 [T,H,W] at 25 fps -> (aug crops uint8 [T',88,88])."""
    rng = np.random.default_rng(seed)
    T, H, W = crops.shape
    speed = rng.uniform(0.75, 1.3)                      # speed change: people mouth the same phrase slower and faster
    idx = np.minimum((np.arange(max(1, int(round(T / speed)))) * speed).astype(int), T - 1)
    x = crops[idx].astype(np.float32)
    x = (x - 127.5) * rng.uniform(0.8, 1.25) + 127.5 + rng.uniform(-25, 25)   # contrast / brightness
    x = np.clip(x, 0, 255).astype(np.uint8)
    my, mx = H - out_size, W - out_size                 # crop jitter (whole-clip offset, +-4 px around centre)
    oy = int(np.clip(my // 2 + rng.integers(-4, 5), 0, my)); ox = int(np.clip(mx // 2 + rng.integers(-4, 5), 0, mx))
    return x[:, oy:oy + out_size, ox:ox + out_size]


def _load_crops_cache(p):
    """Return (crops, valid) or None; a corrupt crops file is deleted so it is regenerated."""
    if not p.exists():
        return None
    try:
        z = np.load(p)
        crops, valid = z["crops"], z["valid"]
        if crops.ndim != 3 or crops.dtype != np.uint8 or len(crops) != len(valid):
            raise ValueError("unexpected crops layout")
        return crops, valid
    except Exception as e:
        print(f"[cache] corrupt crops {p.name} ({type(e).__name__}); deleted, regenerating", flush=True)
        try: p.unlink()
        except OSError: pass
        return None


def get_crops(c, cache, size, scale, detect):
    p = cache / "crops" / f"{c['clip_id']}.npz"
    hit = _load_crops_cache(p)
    if hit:
        return hit
    import mouth
    if detect:
        crops, valid, fps = mouth.crop_video(c["path"], size, scale, return_valid=True, return_fps=True)
    else:
        crops, valid, fps = mouth.load_precropped(c["path"], size)
    n0 = len(crops)
    crops = resample(crops, fps)
    valid = resample(valid[:, None, None], fps)[:, 0, 0] if len(valid) else valid
    if len(valid) != len(crops):
        valid = np.resize(valid, len(crops)) if len(valid) else np.zeros(len(crops), bool)
    if n0:
        atomic_npz(p, crops=crops, valid=valid)
    return crops, valid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dataset.add_args(ap)
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--aug", type=int, default=0, help="augmented variants per train clip")
    ap.add_argument("--size", type=int, default=96); ap.add_argument("--scale", type=float, default=1.2)
    ap.add_argument("--no-detect", action="store_true", help="clips are already cropped mouth videos")
    ap.add_argument("--min-valid", type=float, default=0.6, help="skip clips with less valid-face fraction")
    ap.add_argument("--providers", nargs="+", default=None)
    ap.add_argument("--max-fail-frac", type=float, default=0.2, help="exit non-zero if more than this fraction of clips fail")
    a = ap.parse_args()
    cache = Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    clips = dataset.load_clips(a.root, a.include_tags, target=a.target)
    dataset.guard_path(cache, clips)
    if not clips:
        print("ERROR: no approved, non-excluded clips found under "
              f"{Path(a.root) / 'dataset'}. Record and approve clips first (Label step).", flush=True)
        sys.exit(2)
    enc = None
    st = BatchStats("extract_features", a.max_fail_frac)
    for i, c in enumerate(clips):
        cid = c.get("clip_id", f"#{i}")
        try:
            want = [(0, cache / f"{cid}.npy")]
            if c.get("split") == "train":
                want += [(k, cache / f"{cid}__aug{k}.npy") for k in range(1, a.aug + 1)]
            todo = [(k, p) for k, p in want if load_feat(p) is None]    # corrupt entries are deleted + redone
            if not todo:
                st.cached += 1
                continue
            crops, valid = get_crops(c, cache, a.size, a.scale, not a.no_detect)
            if len(crops) < MIN_FRAMES:
                st.skip(cid, f"too short: {len(crops)} frames (< {MIN_FRAMES}) after decoding/resampling"); continue
            vf = float(valid.mean()) if len(valid) else 0.0
            if vf < a.min_valid:
                st.skip(cid, f"face found in only {vf:.0%} of frames (< {a.min_valid:.0%}); check framing/lighting"); continue
            enc = enc or Encoder(providers=a.providers)
            for k, p in todo:
                x = crops if k == 0 else augment(crops, zlib.crc32(f"{cid}/{k}".encode()))
                if len(x) < MIN_FRAMES:
                    continue
                f = enc.encode(x)
                atomic_npy(p, f.astype(np.float16))
            st.good()
            print(f"[{i+1}/{len(clips)}] {cid}: {len(crops)} frames -> {len(todo)} variant(s) ({100 * (i + 1) // len(clips)}%)", flush=True)
        except ModelNotReady:
            raise                      # a missing model is not a per-clip problem: stop with the clear message
        except Exception as e:
            st.skip(cid, f"{type(e).__name__}: {e}")
    print(f"done: {st.ok} clips encoded, {len(st.skipped)} skipped, {len(clips)} total")
    code = st.finish()
    if code:
        sys.exit(code)


if __name__ == "__main__":
    try:
        main()
    except ModelNotReady as e:
        print(f"ERROR: {e}", flush=True); sys.exit(2)
