"""Windows SendInput typing (KEYEVENTF_UNICODE). Never sends Enter/Tab/newlines."""
import ctypes
import logging
import os
import re
import sys
import time
from ctypes import wintypes

log = logging.getLogger("typer")

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
VK_BACK = 0x08
MAX_LEN = 600

_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f  ]+")
_WS = re.compile(r"\s+")


def sanitize(text):
    """Strip newlines/tabs/control chars (never Enter/Tab); collapse whitespace."""
    text = _CTRL.sub(" ", text or "")
    return _WS.sub(" ", text).strip()[:MAX_LEN]


def chunk(text, size=16):
    """Split into chunks of <= size code points."""
    return [text[i:i + size] for i in range(0, len(text), size)]


if sys.platform == "win32":
    ULONG_PTR = ctypes.c_size_t

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", ULONG_PTR)]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class _U(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]

    _user32 = ctypes.windll.user32
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]


class TypingFailed(RuntimeError):
    """SendInput injected nothing (blocked by Windows, typically UIPI: target window is elevated)."""

    def __init__(self, code=0):
        super().__init__("Windows refused the keystrokes (error %s)" % code)
        self.code = code


def _send_unit(vk, scan, flags):
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.u.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
    n = _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
    if n == 0:
        raise TypingFailed(ctypes.GetLastError())
    return n


def own_pids():
    """Processes whose windows are 'ours': this process, the desktop shell that spawned us
    (LIP_PARENT_PID, else the parent). Windows of these are never typed into."""
    pids = {os.getpid()}
    try:
        pids.add(int(os.environ.get("LIP_PARENT_PID", "") or os.getppid()))
    except (ValueError, OSError):
        pass
    return pids


def foreground_is_self():
    """True if the foreground window belongs to Lip Recorder (the app window or our overlay)."""
    if sys.platform != "win32":
        return False
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return False
    pid = wintypes.DWORD(0)
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value in own_pids()


def has_foreground():
    return sys.platform != "win32" or bool(_user32.GetForegroundWindow())


def _utf16_units(ch):
    b = ch.encode("utf-16-le", "replace")
    return [int.from_bytes(b[i:i + 2], "little") for i in range(0, len(b), 2)]


class Typer:
    def __init__(self, dry_run=False, delay_ms=8, foreground_is_self_fn=foreground_is_self,
                 has_foreground_fn=has_foreground, printer=print):
        self.dry_run = dry_run
        self.delay = delay_ms / 1000.0
        self._fg_self = foreground_is_self_fn
        self._has_fg = has_foreground_fn
        self._print = printer
        self.killed = False          # kill switch latch; set from any thread
        self.last_len = 0            # code points typed for the last phrase
        self.typed_log = []          # dry-run record of emitted actions
        self.last_refused = None     # reason the last type_text() typed nothing

    def kill(self):
        self.killed = True

    def rearm(self):
        self.killed = False

    def block_reason(self):
        """None when typing is allowed right now, else a short plain-language reason."""
        if self.killed:
            return "stopped by the kill switch"
        if self._fg_self():
            return "Lip Recorder is in front; click the app you want to type into"
        if not self._has_fg():
            return "no window has focus"
        return None

    def _blocked(self):
        return self.block_reason() is not None

    def type_text(self, text):
        """Type sanitized text + one space. Returns code points typed
        (0 if refused; partial if the kill switch fired mid-way)."""
        clean = sanitize(text)
        self.last_refused = None
        if not clean:
            return 0
        self.last_refused = self.block_reason()
        if self.last_refused:
            return 0
        typed = 0
        if not self.dry_run:
            self._wait_modifiers_released(2.5)    # hotkey still held (Ctrl+Alt+L to stop) would turn the letters into shortcuts
            if self._blocked():
                return 0
        for part in chunk(clean + " "):
            if self._blocked():
                break
            if self.dry_run:
                self.typed_log.append(("type", part))
                self._print("[dry-run] type %r" % part)
                typed += len(part)
                continue
            for ch in part:
                if self.killed:
                    break
                try:
                    for unit in _utf16_units(ch):
                        _send_unit(0, unit, KEYEVENTF_UNICODE)
                        _send_unit(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
                except TypingFailed as e:
                    self.last_len = typed      # keep what did land so Undo can remove it
                    e.typed = typed
                    raise
                typed += 1
                time.sleep(self.delay)
        self.last_len = typed
        return typed

    def undo_last(self):
        """Backspace the last typed phrase. Returns count sent."""
        n = self.last_len
        if n <= 0 or self._blocked():
            return 0
        if self.dry_run:
            self.typed_log.append(("backspace", n))
            self._print("[dry-run] backspace x%d" % n)
        else:
            self._wait_modifiers_released()
            for _ in range(n):
                if self.killed:
                    break
                _send_unit(VK_BACK, 0, 0)
                _send_unit(VK_BACK, 0, KEYEVENTF_KEYUP)
                time.sleep(self.delay)
        self.last_len = 0
        return n

    @staticmethod
    def _wait_modifiers_released(timeout=1.5):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not any(_user32.GetAsyncKeyState(k) & 0x8000 for k in (0x10, 0x11, 0x12)):
                return
            time.sleep(0.02)
