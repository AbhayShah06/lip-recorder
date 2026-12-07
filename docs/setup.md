# Setup

## What you need

- Windows 10 or 11 (typing into other apps uses the Windows `SendInput` call, so other systems are not supported yet)
- Node.js 22 or newer
- Python 3.12 (3.11 should work, 3.13 is untested)
- A webcam
- ffmpeg, either as `resources\bin\ffmpeg.exe` or anywhere on your PATH. You can also point the `FFMPEG` environment variable at it.
- About 3 GB of free disk space, plus roughly 0.5 GB for every 10 minutes of recording

## Install

```powershell
git clone https://github.com/AbhayShah06/lip-recorder
cd lip-recorder
npm install
python -m venv ml\.venv
ml\.venv\Scripts\pip install -r ml\requirements.txt
ml\.venv\Scripts\python ml\export_onnx.py --download
```

The last command downloads the pretrained encoder (203 MB) and the MediaPipe face model (4 MB) into `ml\models\pretrained\` and checks the encoder against a known hash. You only do this once.

Check the install:

```powershell
ml\.venv\Scripts\python ml\doctor.py
```

Every line it prints says what is wrong and how to fix it.

## Run

```powershell
npm start
```

The first launch asks for a name and your usual words, and runs a camera check. Then you land on the Train tab. If you only want the pages in a browser, run `node server.mjs` and open http://127.0.0.1:5173. Global hotkeys and typing into other apps need the desktop app.

## Build an installer

```powershell
npm run dist
```

This needs `resources\bin\ffmpeg.exe`. The installer lands in `dist\`. The installed app still needs the Python environment and the pretrained model from the steps above, so point it at your checkout by creating `%APPDATA%\lip-recorder\engine.json`:

```json
{ "project": "C:/path/to/lip-recorder" }
```

## Environment variables

| Variable | What it does |
|---|---|
| `FFMPEG` | Full path to `ffmpeg.exe` |
| `LIP_ENGINE_PY` | Python to use for the model code (default `ml\.venv\Scripts\python.exe`) |
| `LIP_PROFILE_DIR` | Use this folder as the profile instead of the active one |
| `LIP_DATA_DIR` | Where `profiles\` lives (default: the project folder) |
| `LIP_PORT` | Port for the local server (default 5173) |
| `LIP_SNAP_MARGIN` | How eagerly a read snaps to one of your practised phrases (default 2.5, lower is stricter, -9 turns it off) |
| `LIP_TTA` | Crop offsets averaged when reading, 1 to 3 (default 3, 1 is fastest) |
| `WHISPER_CLI`, `WHISPER_MODEL`, `WHISPER_MODELS` | Only for transcribing videos where someone speaks, see [labeling](labeling.md) |

## Troubleshooting

- **The box says it cannot start.** The model files are missing. Run the `export_onnx.py --download` step again.
- **Nothing is typed.** Typing is blocked into apps running as administrator, and while Lip Recorder itself is in front. Click the app you want first.
- **Ctrl+Alt+L does nothing.** Another app may already use it. Change the keys in `electron\live.js`.
- **Camera in use.** Close other apps that use the camera. Closing the Lip Recorder window releases it.
- **The face is not found.** Sit about an arm's length away, light your face from the front, and keep your head roughly in frame.
