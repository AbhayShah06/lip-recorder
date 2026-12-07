"""Synthetic 'face' video: still frames with a moving mouth region during given segments."""
import sys

import cv2
import numpy as np


def make(path, segments=((2.0, 5.0),), total=8.0, fps=30, size=(640, 480)):
    w, h = size
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.default_rng(0)
    for i in range(int(total * fps)):
        t = i / fps
        f = np.full((h, w, 3), 120, np.uint8)
        cv2.circle(f, (w // 2, h // 2), 150, (170, 190, 220), -1)
        moving = any(a <= t <= b for a, b in segments)
        ap = int(8 + 14 * abs(np.sin(t * 9))) if moving else 6
        cv2.ellipse(f, (w // 2, int(h * 0.7)), (55, ap), 0, 0, 360, (40, 40, 160), -1)
        if moving:
            f[int(h * .6):int(h * .8), int(w * .35):int(w * .65)] += rng.integers(
                0, 25, (int(h * .8) - int(h * .6), int(w * .65) - int(w * .35), 1), dtype=np.uint8)
        vw.write(f)
    vw.release()


if __name__ == "__main__":
    make(sys.argv[1])
