"""Zero-shot baseline BEFORE training: pretrained Auto-AVSR on approved val/test clips. The go/no-go number.

  python benchmark.py --splits val,test
Prints WER/CER for spoken vs silent clips. Gate (IDEATION.md): if silent WER after adapter training
is still > ~60%, constrain the product (commands / phrase menu).
"""
import argparse
from pathlib import Path
import sys
from common import ML, CACHE, ErrAcc, norm_text, BatchStats, MIN_FRAMES, ModelNotReady
import dataset
from extract_features import get_crops
from encoder import Encoder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dataset.add_args(ap)
    ap.add_argument("--cache", default=str(CACHE)); ap.add_argument("--splits", default="val,test")
    ap.add_argument("--size", type=int, default=96); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--no-detect", action="store_true"); ap.add_argument("--show", type=int, default=5)
    a = ap.parse_args()
    clips = dataset.load_clips(a.root, a.include_tags, set(a.splits.split(",")), a.target)
    if not clips:
        raise SystemExit("no approved clips in those splits")
    cache = Path(a.cache); dataset.guard_path(cache, clips)
    try:
        enc = Encoder()
    except ModelNotReady as e:
        print(f"ERROR: {e}", flush=True); sys.exit(2)
    acc = {"all": ErrAcc(), "spoken": ErrAcc(), "silent": ErrAcc()}; shown = 0
    st = BatchStats("benchmark")
    for c in clips:
        cid = c.get("clip_id", "?")
        try:
            crops, valid = get_crops(c, cache, a.size, a.scale, not a.no_detect)
            if len(crops) < MIN_FRAMES or (valid.mean() if len(valid) else 0) < 0.6:
                st.skip(cid, "no usable face / too short"); continue
            _, lp = enc.encode(crops, want_logp=True)
            hyp = enc.greedy_text(lp)
            for k in ("all", c["kind"]):
                acc[k].add(c["text"], hyp)
            st.good()
            if shown < a.show:
                shown += 1; print(f"[{c['kind']}] REF: {norm_text(c['text'])}\n         HYP: {norm_text(hyp)}")
        except Exception as e:
            st.skip(cid, f"{type(e).__name__}: {e}")
    for k in ("spoken", "silent", "all"):
        print(f"zero-shot {k:6s}: {acc[k]}")
    code = st.finish()
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
