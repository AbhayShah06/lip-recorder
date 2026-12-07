# live: the live engine

Watches the webcam, detects silent mouthing, decodes it and types the text into the focused app. It never presses Enter, Tab or a newline.

The desktop app starts it for you: `electron/live.js` registers the global hotkeys (Ctrl+Alt+L, Ctrl+Alt+T, Ctrl+Alt+K, and Esc while the box is open) and talks to `worker.py` with one JSON message per line over stdin and stdout. See [docs/usage.md](../docs/usage.md) for what the keys do.

## Files

| File | Purpose |
|---|---|
| `worker.py` | Entry point used by the app. Commands in: `start`, `stop`, `toggle`, `flush`, `cancel`, `kill`, `typing`, `quit`. Events out: `ready`, `state`, `partial`, `result`, `status`, `error`. |
| `engine.py` | The phrase loop: camera, motion detector, crop, decode, type. |
| `vad.py` | Motion based start and end of a phrase. |
| `capture.py` | Camera access and a rolling frame buffer. |
| `model.py` | Loads the trained model (or falls back to the general one) and decodes. |
| `typer.py` | Types with `SendInput`, never into Lip Recorder's own window, never Enter or Tab. |
| `config.py`, `config.json` | Settings and their defaults. A profile's own `live.json` overrides them. |
| `app.py`, `start-live.cmd` | An older standalone runner without the desktop app. Handy for trying the engine on a video file with `--fake-video clip.mp4 --dry-run`. |

## Settings

The ones worth knowing, in `config.json`:

| Setting | Meaning | Default |
|---|---|---|
| `start_s` | Motion needed before a phrase counts as started | 0.25 s |
| `end_s` | Stillness that ends a phrase. Raise it if sentences get split. | 1.0 s |
| `min_phrase_s` | Shorter than this is ignored | 0.3 s |
| `lead_pad_s` | Video kept before the detected start. Raise it if first words go missing. | 0.5 s |
| `pad_s` | Video kept after the end | 0.2 s |
| `min_confidence` | Do not type below this (0 types everything) | 0 |

## Safety

- Hotkeys need no admin rights. The camera is released when listening stops.
- Nothing is typed while killed (Ctrl+Alt+K), or while Lip Recorder is the front window.
- Text is sanitised and typed as Unicode key events, not through the clipboard.
- There is no network code. Logs hold no video and no decoded text.

## Learning loop

With "keep a clip of each phrase" on (the default), every phrase is saved to `live-captures` as an mp4 and a small JSON file in your profile, always `local-only`. Correct the text on the Live tab and it becomes a training clip.

## Known limits

Typing into windows that run as administrator is blocked by Windows. The phrase detector looks at motion in a fixed lower-face area, so keep your head roughly in frame.

Tests: `ml\.venv\Scripts\python -m pytest -q live`. One test (the fake-video end to end one) needs a window to have focus and fails on a locked screen.
