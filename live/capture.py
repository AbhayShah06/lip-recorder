"""Webcam (or replayed video file) capture thread with a rolling frame buffer.

The camera is opened on start() and released on stop(), so the LED goes off when OFF.
"""
import logging
import sys
import threading
import time
from collections import deque

import cv2

log = logging.getLogger("capture")


def camera_privacy_denied():
    """True when Windows camera privacy is set to Deny for desktop apps (best effort, False if unknown)."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, base) as k:
                    if winreg.QueryValueEx(k, "Value")[0] == "Deny":
                        return True
            except OSError:
                continue
    except Exception:
        pass
    return False


class Capture:
    def __init__(self, camera_index=0, width=1280, height=720, fps=30,
                 buffer_seconds=12, fake_video=None, on_frame=None, on_end=None,
                 max_store_width=640, opener=None):
        self.camera_index, self.width, self.height, self.req_fps = camera_index, width, height, fps
        self.buffer_seconds = buffer_seconds
        self.fake_video = fake_video
        self.on_frame = on_frame      # callback(t, frame) in capture thread; keep it cheap
        self.on_end = on_end          # callback(reason) when source ends / fails
        self.fps = float(fps)
        self.buf = deque()
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.error = None
        self.latest = None
        self.error_kind = None        # "denied" | "open" | "noframe" | "lost" | "eof"
        self.max_store_width = max_store_width
        self._opener = opener         # callable(index) -> cv2.VideoCapture-like; tests inject a fake

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return True
        self._stop.clear()
        self.error = None
        with self.lock:
            self.buf.clear()
        self.error_kind = None
        try:
            if self.fake_video:
                cap = cv2.VideoCapture(self.fake_video)
            elif self._opener:
                cap = self._opener(self.camera_index)
            else:
                cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self.fake_video:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
        except Exception as e:
            self.error, self.error_kind = "cannot open video source: %s" % type(e).__name__, "open"
            log.error(self.error)
            return False
        if not cap.isOpened():
            cap.release()
            self.error = "cannot open video source"
            self.error_kind = "denied" if (not self.fake_video and camera_privacy_denied()) else "open"
            log.error(self.error)
            return False
        first = None
        if not self.fake_video:      # a camera can open yet deliver nothing (shutter closed, blocked by policy)
            for _ in range(30):
                ok, first = cap.read()
                if ok and first is not None:
                    break
                first = None
                time.sleep(0.1)
            if first is None:
                cap.release()
                self.error, self.error_kind = "camera opened but sent no picture", "noframe"
                log.error(self.error)
                return False
        native = cap.get(cv2.CAP_PROP_FPS)
        self.fps = native if native and 1 < native < 241 else float(self.req_fps)
        self._thread = threading.Thread(target=self._run, args=(cap, first), daemon=True, name="capture")
        self._thread.start()
        log.info("capture started fps=%.1f", self.fps)
        return True

    def stop(self):
        """Stop and release the camera (blocks briefly until released)."""
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3)
        self._thread = None
        with self.lock:
            self.buf.clear()
        log.info("capture stopped, camera released")

    def _shrink(self, frame):
        w = frame.shape[1]
        if self.max_store_width and w > self.max_store_width:
            h = int(frame.shape[0] * self.max_store_width / w)
            return cv2.resize(frame, (self.max_store_width, h), interpolation=cv2.INTER_AREA)
        return frame

    def _run(self, cap, first=None):
        reason = "stopped"
        period = 1.0 / self.fps
        nxt = time.monotonic()
        measured = deque(maxlen=60)
        try:
            while not self._stop.is_set():
                if first is not None:
                    ok, frame, first = True, first, None
                else:
                    ok, frame = cap.read()
                if not ok or frame is None:
                    reason = "eof" if self.fake_video else "camera read failed"
                    break
                frame = self._shrink(frame)
                now = time.monotonic()
                if self.fake_video:  # pace file replay in real time
                    nxt += period
                    delay = nxt - now
                    if delay > 0:
                        time.sleep(delay)
                    now = time.monotonic()
                measured.append(now)
                if len(measured) > 10:
                    self.fps = (len(measured) - 1) / max(measured[-1] - measured[0], 1e-6) \
                        if not self.fake_video else self.fps
                with self.lock:
                    self.buf.append((now, frame))
                    cutoff = now - self.buffer_seconds
                    while self.buf and self.buf[0][0] < cutoff:
                        self.buf.popleft()
                    self.latest = frame
                if self.on_frame:
                    try:
                        self.on_frame(now, frame)
                    except Exception:
                        log.exception("on_frame failed")
        finally:
            cap.release()
            if reason != "stopped":
                self.error = reason
                self.error_kind = "eof" if reason == "eof" else "lost"
                if self.on_end:
                    try:
                        self.on_end(reason)
                    except Exception:
                        log.exception("on_end failed")

    def get_between(self, t0, t1):
        with self.lock:
            return [(t, f) for t, f in self.buf if t0 <= t <= t1]
