"""Silent-speech live app: overlay + global hotkeys. Run: python app.py [--help]."""
import argparse
import base64
import logging
import os
import queue
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as config_mod  # noqa: E402
from config import HERE  # noqa: E402


def setup_logging():
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    path = os.path.join(HERE, "logs", "live-%s.log" % datetime.now().strftime("%Y%m%d"))
    logging.basicConfig(filename=path, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")


def calibrate(cfg, fake_video=None):
    """Record 10 s resting + 10 s mouthing, set motion_threshold in config.json."""
    import cv2  # noqa: F401
    from capture import Capture
    from vad import MotionMeter, compute_threshold

    def record(label, secs=10):
        meter, vals = MotionMeter(tuple(cfg["roi"])), []
        cap = Capture(cfg["camera_index"], cfg["width"], cfg["height"], cfg["fps"],
                      fake_video=fake_video, on_frame=lambda t, f: vals.append(meter(f)))
        input("\n%s for %ds. Press Enter to begin..." % (label, secs)) if not fake_video else None
        if not cap.start():
            sys.exit("camera error: %s" % cap.error)
        t0 = time.monotonic()
        while time.monotonic() - t0 < secs and cap.running:
            time.sleep(0.1)
        cap.stop()
        return vals[10:]

    rest = record("Rest: face still, lips closed")
    mouth = record("Mouth: silently mouth sentences continuously")
    if len(rest) < 20 or len(mouth) < 20:
        sys.exit("not enough frames recorded")
    thr, ok = compute_threshold(rest, mouth)
    print("rest p97=%.2f mouth median=%.2f -> threshold %.2f%s" % (
        sorted(rest)[int(len(rest) * .97)], sorted(mouth)[len(mouth) // 2], thr,
        "" if ok else "  (WARNING: weak separation; check lighting/framing)"))
    cfg["motion_threshold"] = thr
    config_mod.save(cfg)
    print("saved to config.json")


def run_headless(engine, secs):
    engine.on_state = lambda s: print("state:", s)
    engine.on_status = lambda s: print("status:", s)
    engine.on_result = lambda r: print("result: conf=%.2f typed=%s latency=%.2fs text=%r" % (
        r["confidence"], r["typed"], r["latency"], r["text"]))
    engine.start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs and engine.cap.running:
        time.sleep(0.1)
    time.sleep(1.5)
    while not engine.jobs.empty():
        time.sleep(0.2)
    time.sleep(1.0)
    engine.stop()


def run_gui(engine, cfg, autostart, max_seconds):
    import tkinter as tk
    import cv2
    try:
        import keyboard
    except Exception:
        keyboard = None

    cmds = queue.Queue()
    root = tk.Tk()
    root.title("Silent Speech Live")
    root.attributes("-topmost", bool(cfg["always_on_top"]))
    root.resizable(False, False)
    colors = {"ON": "#1db954", "OFF": "#888888", "KILLED": "#d12b2b"}

    top = tk.Frame(root)
    top.pack(padx=10, pady=8, fill="x")
    dot = tk.Canvas(top, width=48, height=48, highlightthickness=0)
    oval = dot.create_oval(4, 4, 44, 44, fill=colors["OFF"], outline="")
    dot.pack(side="left")
    state_lbl = tk.Label(top, text="OFF", font=("Segoe UI", 20, "bold"))
    state_lbl.pack(side="left", padx=10)
    tk.Label(root, text="%s toggle | %s KILL | %s undo" % (
        cfg["hotkey_toggle"], cfg["hotkey_kill"], cfg["hotkey_undo"]),
        font=("Segoe UI", 8)).pack()
    model_lbl = tk.Label(root, text="model: " + engine.model_status, font=("Segoe UI", 9),
                         fg="#b36b00" if engine.demo else "#1a6b2f")
    model_lbl.pack(anchor="w", padx=10)
    status_var, text_var, lat_var = tk.StringVar(value="idle"), tk.StringVar(value="-"), tk.StringVar(value="latency: -")
    tk.Label(root, textvariable=status_var, font=("Segoe UI", 9)).pack(anchor="w", padx=10)
    tk.Label(root, textvariable=text_var, font=("Segoe UI", 11), wraplength=300,
             justify="left").pack(anchor="w", padx=10, pady=4)
    tk.Label(root, textvariable=lat_var, font=("Segoe UI", 9)).pack(anchor="w", padx=10)
    prev_on = tk.BooleanVar(value=bool(cfg["show_preview"]))
    top_on = tk.BooleanVar(value=bool(cfg["always_on_top"]))
    row = tk.Frame(root)
    row.pack(padx=10, pady=4, fill="x")
    tk.Checkbutton(row, text="preview", variable=prev_on).pack(side="left")
    tk.Checkbutton(row, text="on top", variable=top_on,
                   command=lambda: root.attributes("-topmost", top_on.get())).pack(side="left")
    btns = tk.Frame(root)
    btns.pack(padx=10, pady=6, fill="x")
    tk.Button(btns, text="Toggle", command=lambda: cmds.put("toggle")).pack(side="left")
    tk.Button(btns, text="Undo", command=lambda: cmds.put("undo")).pack(side="left", padx=4)
    tk.Button(btns, text="KILL", fg="white", bg="#d12b2b", command=lambda: cmds.put("kill")).pack(side="right")
    img_lbl = tk.Label(root)

    engine.on_state = lambda s: cmds.put(("state", s))
    engine.on_status = lambda s: cmds.put(("status", s))
    engine.on_result = lambda r: cmds.put(("result", r))

    if keyboard:
        try:
            keyboard.add_hotkey(cfg["hotkey_toggle"], lambda: cmds.put("toggle"))
            keyboard.add_hotkey(cfg["hotkey_kill"], lambda: (engine.typer.kill(), cmds.put("kill")))
            keyboard.add_hotkey(cfg["hotkey_undo"], lambda: cmds.put("undo"))
        except Exception as e:
            status_var.set("hotkeys unavailable: %s" % e)
    else:
        status_var.set("`keyboard` package missing: no global hotkeys")

    def set_state(s):
        dot.itemconfig(oval, fill=colors.get(s, "#888"))
        state_lbl.config(text=s, fg=colors.get(s, "#888"))

    t_start = time.monotonic()

    def poll():
        try:
            while True:
                c = cmds.get_nowait()
                if c == "toggle":
                    engine.toggle()
                elif c == "kill":
                    engine.kill()
                elif c == "undo":
                    n = engine.undo()
                    status_var.set("undid %d chars" % n)
                elif c[0] == "state":
                    set_state(c[1])
                elif c[0] == "status":
                    status_var.set(c[1])
                elif c[0] == "result":
                    r = c[1]
                    text_var.set("%s%s (%.2f)" % ("" if r["typed"] else "[not typed] ", r["text"], r["confidence"]))
                    lat_var.set("latency: %.1fs" % r["latency"])
                    status_var.set("typed" if r["typed"] else "not typed")
        except queue.Empty:
            pass
        if prev_on.get() and engine.listening and engine.cap.latest is not None:
            try:
                small = cv2.resize(engine.cap.latest, (240, 135))
                ok, png = cv2.imencode(".png", small)
                img = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
                img_lbl.config(image=img)
                img_lbl.image = img
                img_lbl.pack(padx=10, pady=4)
            except Exception:
                pass
        elif img_lbl.winfo_manager():
            img_lbl.pack_forget()
        if max_seconds and time.monotonic() - t_start > max_seconds:
            on_close()
            return
        root.after(50, poll)

    def on_close():
        engine.kill()
        if keyboard:
            try:
                keyboard.unhook_all_hotkeys()
            except Exception:
                pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    if autostart:
        cmds.put("toggle")
    poll()
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="Silent speech live typer (never presses Enter).")
    ap.add_argument("--fake-video", help="replay this mp4 instead of the webcam")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--demo", action="store_true", help="force the DummyRecognizer")
    ap.add_argument("--dry-run", action="store_true", help="print instead of typing")
    ap.add_argument("--headless", action="store_true", help="no GUI (testing)")
    ap.add_argument("--autostart", action="store_true", help="start listening immediately")
    ap.add_argument("--max-seconds", type=float, default=0, help="auto-exit after N seconds")
    a = ap.parse_args()
    setup_logging()
    cfg = config_mod.load()
    if a.calibrate:
        return calibrate(cfg, a.fake_video)
    from engine import Engine
    engine = Engine(cfg, fake_video=a.fake_video, force_demo=a.demo,
                    dry_run=True if (a.dry_run or a.fake_video) else None)
    if a.fake_video and not a.dry_run:
        print("note: --fake-video implies --dry-run")
    if a.headless:
        run_headless(engine, a.max_seconds or 30)
    else:
        run_gui(engine, cfg, a.autostart, a.max_seconds)


if __name__ == "__main__":
    main()
