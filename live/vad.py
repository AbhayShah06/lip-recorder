"""Visual voice-activity detection: motion measure + hysteresis state machine."""
from collections import deque

import cv2
import numpy as np


def phrase_budget(max_delay_s, end_s=0.8, est_decode_s=2.0, floor_s=2.0):
    """Longest phrase (seconds) we may collect so that end-silence + decoding still fits max_delay_s."""
    return max(floor_s, float(max_delay_s) - float(end_s) - float(est_decode_s))


class MotionMeter:
    """Brightness-invariant frame-difference energy over a fixed lower-face ROI."""

    def __init__(self, roi=(0.28, 0.50, 0.72, 0.88)):
        self.roi = roi
        self.prev = None

    def reset(self):
        self.prev = None

    def __call__(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = self.roi
        crop = frame_bgr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        if crop.size == 0:
            return 0.0
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (64, 32), interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
        g -= g.mean()  # ignore global exposure shifts
        if self.prev is None:
            self.prev = g
            return 0.0
        m = float(np.abs(g - self.prev).mean())
        self.prev = g
        return m


class PhraseVAD:
    """Feed (t, motion); returns events: ('start', t) ('end', t0, t1[, split]) ('discard', t0, t1).

    Starts when motion > threshold continuously (short dips tolerated) for start_s.
    Ends after end_s of stillness (end time = last active moment).
    A phrase that reaches max_s while still active is split at the stillest moment in its
    second half: ('end', t0, cut, True) is returned and the VAD stays in the speaking state
    with the remainder as the next phrase, so output is never delayed past the budget.
    Phrases shorter than min_phrase_s are discarded. `max_s` may be changed at any time.
    """

    DIP_GRACE = 0.15
    SMOOTH_S = 0.3

    def __init__(self, threshold=2.0, start_s=0.25, end_s=0.8, min_s=0.6, max_s=10.0):
        self.thr, self.start_s, self.end_s = threshold, start_s, end_s
        self.min_s, self.max_s = min_s, max_s
        self.reset()

    def reset(self):
        self.state = "idle"
        self.cand_start = None
        self.last_active = None
        self.t0 = None
        self.hist = deque()   # (t, motion) since t0, for choosing a split point

    @property
    def speaking(self):
        return self.state == "speaking"

    def update(self, t, motion):
        active = motion > self.thr
        ev = []
        if self.state == "idle":
            if active:
                if self.cand_start is None:
                    self.cand_start = t
                    self.hist.clear()
                self.hist.append((t, motion))
                self.last_active = t
                if t - self.cand_start >= self.start_s:
                    self.state, self.t0 = "speaking", self.cand_start
                    ev.append(("start", self.t0))
            elif self.cand_start is not None:
                self.hist.append((t, motion))
                if t - self.last_active > self.DIP_GRACE:
                    self.cand_start = None
                    self.hist.clear()
        else:
            self.hist.append((t, motion))
            if active:
                self.last_active = t
            if t - self.t0 >= self.max_s:
                ev.append(self._split(t))
            elif t - self.last_active >= self.end_s:
                ev.append(self._finish(self.last_active))
        return ev

    def _split(self, now):
        """Cut at the stillest moment between 50% and 100% of the allowed length."""
        lo, hi = self.t0 + 0.5 * self.max_s, self.t0 + self.max_s
        pts = [(t, m) for t, m in self.hist if t <= hi]
        if len(pts) < 3:
            cut = hi
        else:
            ts = np.array([p[0] for p in pts])
            ms = np.array([p[1] for p in pts], float)
            sm = np.empty_like(ms)
            for i, t in enumerate(ts):          # trailing-centred moving mean over SMOOTH_S
                sel = np.abs(ts - t) <= self.SMOOTH_S / 2
                sm[i] = ms[sel].mean()
            cand = np.where(ts >= lo)[0]
            if len(cand) == 0:
                cut = hi
            else:
                # lowest smoothed motion; on ties prefer the latest sample (longest phrase)
                best = min(cand, key=lambda i: (round(float(sm[i]), 6), -ts[i]))
                cut = float(ts[best])
        t0 = self.t0
        self.t0 = cut
        while self.hist and self.hist[0][0] < cut:
            self.hist.popleft()
        return ("end", t0, cut, True)

    def _finish(self, t1):
        t0 = self.t0
        kind = "end" if (t1 - t0) >= self.min_s else "discard"
        self.state, self.cand_start, self.last_active, self.t0 = "idle", None, None, None
        self.hist.clear()
        return (kind, t0, t1)


def compute_threshold(rest, mouth):
    """Pick a threshold between resting-face and mouthing motion samples.

    Returns (threshold, ok). ok=False when the two are not separable.
    """
    rest, mouth = np.asarray(rest, float), np.asarray(mouth, float)
    rest_hi = float(np.percentile(rest, 97))
    mouth_mid = float(np.percentile(mouth, 50))
    ok = mouth_mid > rest_hi * 1.2
    thr = rest_hi + 0.35 * max(mouth_mid - rest_hi, 0.0) if ok else rest_hi * 1.5
    return round(max(thr, 0.3), 3), ok
