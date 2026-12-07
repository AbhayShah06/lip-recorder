"""Pipeline: capture -> motion -> VAD -> (worker) crop+decode -> type -> save capture."""
import json
import logging
import os
import queue
import threading
import time
from datetime import datetime

import cv2

import model as model_mod
from capture import Capture
from config import HERE
from typer import Typer
from vad import MotionMeter, PhraseVAD

log = logging.getLogger("engine")
CAPTURE_DIR = os.path.join(HERE, "captures")
TAG = "local-only"  # live captures are ALWAYS local-only


def save_capture(frames, fps, result, typed, capture_dir=CAPTURE_DIR):
    """Save raw phrase clip (.mp4) + metadata (.json). Returns base path."""
    d = os.path.join(capture_dir, TAG)
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(base + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    meta = {"text": result.get("text", ""), "confidence": float(result.get("confidence", 0.0)),
            "corrected_text": None, "tag": TAG, "typed": bool(typed), "fps": fps}
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return base


class Engine:
    """Callbacks (all optional, may be called from worker threads):
    on_state(str), on_result(dict), on_status(str)."""

    def __init__(self, cfg, fake_video=None, force_demo=False, dry_run=None,
                 capture_dir=CAPTURE_DIR, on_state=None, on_result=None, on_status=None, profile_dir=None,
                 on_partial=None):
        """cfg = tuning dict, optionally merged with the user's live.json (typing, min_confidence, camera_index, motion_threshold)."""
        cfg = dict(cfg)
        cfg.setdefault("confidence_threshold", cfg.get("min_confidence", 0.3))
        cfg.setdefault("dry_run", not cfg.get("typing", False))     # typing is OFF unless the user turned it on
        cfg.setdefault("motion_threshold", 2.0)
        cfg.setdefault("camera_index", 0)
        cfg.setdefault("buffer_seconds", 14)
        cfg.setdefault("max_phrase_s", max(3.0, min(8.0, float(cfg.get("max_delay_s", 10)) - 2.0)))
        self.cfg = cfg
        self.capture_dir = capture_dir
        self.on_state, self.on_result, self.on_status = on_state, on_result, on_status
        self.on_partial = on_partial
        self.preview = bool(cfg.get("live_preview", True))
        self.preview_every_s = float(cfg.get("preview_every_s", 1.2))
        self.preview_window_s = float(cfg.get("preview_window_s", 8.0))
        self.preview_max_decode_s = float(cfg.get("preview_max_decode_s", 5.0))
        self._gen = 0                  # bumped when a phrase ends / session stops: stale partials are dropped
        self._partial_req = None       # pending preview request (gen, frames, fps)
        self._partial_busy = False     # True from request until its decode finished: never two previews in flight
        self._decode_busy = False      # a decode (partial or final) is running right now
        self._last_decode_s = 0.0      # pure decode time of the most recent decode
        self._next_partial = 0.0
        ld = model_mod.load(profile_dir=profile_dir, demo=force_demo)
        self.loaded = ld
        self.crop_fn = ld.crop
        self.recognizer = type("R", (), {"decode": staticmethod(ld.decode)})()
        self.model_status = "%s: %s" % (ld.mode, ld.detail) if ld.detail else ld.mode
        self.demo = force_demo
        self.typer = Typer(dry_run=cfg["dry_run"] if dry_run is None else dry_run,
                           delay_ms=cfg["inter_key_delay_ms"])
        self.meter = MotionMeter(tuple(cfg["roi"]))
        self.vad = PhraseVAD(cfg["motion_threshold"], cfg["start_s"], cfg["end_s"],
                             cfg["min_phrase_s"], cfg["max_phrase_s"])
        self.cap = Capture(cfg["camera_index"], cfg["width"], cfg["height"], cfg["fps"],
                           cfg["buffer_seconds"], fake_video, self._on_frame, self._on_end)
        self.jobs = queue.Queue()
        self.listening = False
        self.last_latency = None
        self._calib = None
        self._session_phrases = 0
        self._last_end = 0.0
        self._cancel_t = 0.0
        self._t_ready = 0.0
        self.motion = 0.0
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True, name="decode").start()

    # --- state control -------------------------------------------------
    def state(self):
        if self.typer.killed:
            return "KILLED"
        return "ON" if self.listening else "OFF"

    def _emit_state(self):
        if self.on_state:
            self.on_state(self.state())

    def start(self):
        with self._lock:
            self.typer.rearm()
            if self.listening:
                return True
            self.meter.reset()
            self.vad.reset()
            self._session_phrases = 0
            self._last_end = 0.0
            self._t_ready = time.monotonic() + 1.3
            self._calib = [] if self.cfg.get("auto_threshold", True) else None
            if self._calib is not None and self.on_status:
                self.on_status("hold still for a second...")
            ok = self.cap.start()
            self.listening = ok
            if not ok and self.on_status:
                self.on_status("camera error: %s" % self.cap.error)
        self._emit_state()
        return ok

    def stop(self):
        with self._lock:
            tail = None
            if self.listening and (self._session_phrases == 0 or self.vad.speaking) and not self.typer.killed:
                # Nothing was picked up by the pause detector: read everything since start as ONE phrase (silent mouthing is subtle).
                now = time.monotonic()
                tail = self.cap.get_between(max(self._t_ready, self._last_end, now - 12.0), now)
            self.listening = False
            self._gen += 1
            self._partial_req = None
            self.cap.stop()
            self.vad.reset()
            self._drain()
            if tail and len(tail) >= 12:
                self.jobs.put((time.monotonic(), tail, self.cap.fps))
                if self.on_status:
                    self.on_status("reading what you mouthed...")
        self._emit_state()

    def cancel(self):
        """Esc: stop listening and throw away anything not typed yet (including a decode already running)."""
        with self._lock:
            self._cancel_t = time.monotonic()
            self.listening = False
            self._gen += 1
            self._partial_req = None
            self.cap.stop()
            self.vad.reset()
            self._drain()
        self._emit_state()

    def flush(self):
        """Read what was mouthed since the last phrase ended, right now (no waiting for the pause detector). Keeps listening."""
        with self._lock:
            if not self.listening or self.typer.killed:
                return False
            now = time.monotonic()
            frames = self.cap.get_between(max(self._t_ready, self._last_end, now - 12.0), now)
            self._last_end = now
            self._gen += 1
            self._partial_req = None
            self.vad.reset()
            if len(frames) < 12:
                if self.on_status:
                    self.on_status("nothing to read yet")
                return False
            self.jobs.put((now, frames, self.cap.fps))
            if self.on_status:
                self.on_status("reading what you mouthed...")
            return True

    def toggle(self):
        if self.listening and not self.typer.killed:
            self.stop()
        else:
            self.start()

    def kill(self):
        """Immediate: stop typing first (flag), then release the camera."""
        self.typer.kill()
        self.stop()

    def set_typing(self, on):
        self.typer.dry_run = not on

    def undo(self):
        return self.typer.undo_last()

    def _drain(self):
        try:
            while True:
                self.jobs.get_nowait()
        except queue.Empty:
            pass

    # --- capture-thread side -------------------------------------------
    def _on_frame(self, t, frame):
        if not self.listening:
            return
        self.motion = self.meter(frame)
        if self._calib is not None:      # first ~1.2 s after start: mouth closed and still -> learn this camera's noise floor
            self._calib.append(self.motion)
            if len(self._calib) < 36:
                return
            rest = sorted(self._calib[4:])
            p95 = rest[int(len(rest) * 0.95) - 1]
            thr = min(3.0, max(0.15, p95 * 1.6 + 0.03))   # silent mouthing is subtle (about 0.2-0.4), so stay close to the noise floor
            self._calib = None
            self._t_ready = time.monotonic()
            self.vad.thr = thr
            log.info("auto threshold %.2f (rest p95 %.2f)", thr, p95)
            if self.on_status:
                self.on_status("ready: mouth a phrase, then pause")
            return
        for ev in self.vad.update(t, self.motion):
            if ev[0] == "start":
                self._next_partial = time.monotonic() + self.preview_every_s
                if self.on_status:
                    self.on_status("hearing lips...")
            elif ev[0] == "discard":
                if self.on_status:
                    self.on_status("ignored (too short)")
            elif ev[0] == "end":
                self._last_end = max(self._last_end, ev[2])
                if len(ev) < 4:
                    self._gen += 1     # real phrase end (not a max-length split): older previews are stale
                pad = self.cfg["pad_s"]
                frames = self.cap.get_between(ev[1] - float(self.cfg.get("lead_pad_s", 0.5)), ev[2] + pad)   # longer lead: quiet first words start before motion crosses the threshold
                if len(frames) >= 4:
                    self.jobs.put((time.monotonic(), frames, self.cap.fps))
                    if self.on_status:
                        self.on_status("decoding %.1fs phrase..." % (ev[2] - ev[1]))
        self._maybe_preview()

    def _maybe_preview(self):
        """Capture thread: queue a re-decode of the phrase so far, at most every preview_every_s."""
        now = time.monotonic()
        if (not self.preview or not self.on_partial or not self.vad.speaking or self.vad.t0 is None
                or now < self._next_partial):
            return
        self._next_partial = now + self.preview_every_s
        if self._partial_busy or self._decode_busy or not self.jobs.empty():
            return
        if self._last_decode_s > self.preview_max_decode_s:
            return
        try:
            frames = self.cap.get_between(max(self.vad.t0, now - self.preview_window_s), now)
        except Exception:
            return
        if len(frames) < 8:
            return
        self._partial_busy = True
        self._partial_req = (self._gen, frames, self.cap.fps)

    def _on_end(self, reason):
        if self.listening:
            self.listening = False
            if self.on_status:
                self.on_status("source ended: %s" % reason)
            self._emit_state()

    # --- worker thread --------------------------------------------------
    def _worker(self):
        while True:
            try:
                t_end, tf, fps = self.jobs.get(timeout=0.05)   # finals always first
            except queue.Empty:
                req, self._partial_req = self._partial_req, None
                if req:
                    try:
                        self._run_partial(*req)
                    except Exception:
                        log.exception("partial decode failed")
                    finally:
                        self._partial_busy = False
                continue
            try:
                self._decode_busy = True
                self.process(t_end, tf, fps)
            except Exception:
                log.exception("phrase processing failed")
                if self.on_status:
                    self.on_status("decode error (see logs)")
            finally:
                self._decode_busy = False

    def _run_partial(self, gen, timed_frames, fps):
        if gen != self._gen or not self.listening or len(timed_frames) < 8:
            return None
        t0 = time.monotonic()
        self._decode_busy = True
        try:
            mouth = self.crop_fn([f for _, f in timed_frames])
            res = self.recognizer.decode(mouth, fps)
        except Exception as e:
            log.info("partial skipped: %s", e)
            return None
        finally:
            self._decode_busy = False
        self._last_decode_s = time.monotonic() - t0
        text = (res.get("text", "") or "").strip()
        # drop if the phrase ended meanwhile or a final is waiting
        if not text or gen != self._gen or not self.jobs.empty() or not self.listening:
            return None
        out = {"text": text, "confidence": float(res.get("confidence", 0.0)), "decode_s": self._last_decode_s}
        if self.on_partial:
            self.on_partial(out)
        return out

    def process(self, t_end, timed_frames, fps):
        self._session_phrases += 1
        frames = [f for _, f in timed_frames]
        t_dec = time.monotonic()
        try:
            mouth = self.crop_fn(frames)
        except Exception as e:
            log.info("crop failed: %s", e)
            if self.on_status:
                self.on_status("no face/mouth found")
            return None
        try:
            res = self.recognizer.decode(mouth, fps)
        except Exception as e:
            log.exception("decode failed")
            if self.on_status:
                self.on_status("decode failed: %s" % type(e).__name__)
            return None
        text, conf = res.get("text", ""), float(res.get("confidence", 0.0))
        if t_end <= self._cancel_t:
            return None            # cancelled with Esc while this was decoding: type nothing
        typed = 0
        if text.strip() and conf >= self.cfg["confidence_threshold"] and not self.typer.killed:
            typed = self.typer.type_text(text)
        self.last_latency = time.monotonic() - t_end
        self._last_decode_s = time.monotonic() - t_dec
        try:
            save_capture(frames, fps, res, typed > 0, self.capture_dir)
        except Exception:
            log.exception("save_capture failed")
        log.info("phrase decoded chars=%d conf=%.2f typed=%d latency=%.2fs",
                 len(text), conf, typed, self.last_latency)
        out = {"text": text, "confidence": conf, "typed": typed > 0,
               "latency": self.last_latency, "mode": self.loaded.mode}
        if self.on_result:
            self.on_result(out)
        return out
