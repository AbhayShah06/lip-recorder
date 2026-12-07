# Setup

Most people should use the installer from the [Releases page](https://github.com/AbhayShah06/lip-recorder/releases) (`Lip-Recorder-Setup-<version>.exe`). The first launch downloads about 1 GB of components and that is all the setup there is. This page covers the developer route, which runs from a git checkout, and what the installed app does.

## What you need

- Windows 10 or 11 (typing into other apps uses the Windows `SendInput` call, so other systems are not supported yet)
- A webcam
- For the developer route only: Node.js 22 or newer, and Python 3.12 (3.11 should work, 3.13 is untested)
- About 3 GB of free disk space, plus roughly 0.5 GB for every 10 minutes of recording

ffmpeg is no longer a manual step. The setup script fetches it (see below).

## Install from a checkout

```powershell
git clone https://github.com/AbhayShah06/lip-recorder
cd lip-recorder
npm install
python -m venv ml\.venv
ml\.venv\Scripts\pip install -r ml\requirements.txt
ml\.venv\Scripts\python ml\export_onnx.py --download
```

The last command does three things, each once:

- downloads the pretrained encoder (203 MB) into `ml\models\pretrained\` and checks it against a known hash
- downloads the MediaPipe face model (4 MB) next to it
- if `ffmpeg.exe` and `ffprobe.exe` are not already found (in `resources\bin`, on your PATH, or via `FFMPEG`), downloads an ffmpeg build (about 115 MB) into `resources\bin\`

If you already have ffmpeg, the last step is skipped.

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

## Updates

The desktop app checks GitHub's public release list for a newer `Lip-Recorder-Setup-<version>.exe` (see [README](../README.md#updates)). The code is in `electron\updater.js`, with the banner in `public\update.js`. Pre-releases are included, ordered by version. A release is only offered if its installer is published with a SHA-256 digest, and the download is refused if the digest does not match.

Run the tests for it with:

```powershell
node tools\test-updater.mjs
```

They use a stubbed GitHub, so they need no network.

## Build an installer

```powershell
npm run dist
```

This needs `resources\bin\ffmpeg.exe`, which the setup step above provides. The installer lands in `dist\`. The installed app still needs the Python environment and the pretrained model from the steps above, so point it at your checkout by creating `%APPDATA%\lip-recorder\engine.json`:

```json
{ "project": "C:/path/to/lip-recorder" }
```

For a machine that only runs the installer, the first launch downloads the components instead, into `%LOCALAPPDATA%\lip-recorder-engine`.

## Where things live

| What | Where |
|---|---|
| Recordings, profiles, trained models, settings | `%APPDATA%\lip-recorder` (or the project folder in a checkout) |
| Downloaded components (installed app) | `%LOCALAPPDATA%\lip-recorder-engine` |
| Downloaded updates | `%APPDATA%\lip-recorder\updates` |

## Environment variables

| Variable | What it does |
|---|---|
| `FFMPEG` | Full path to `ffmpeg.exe` (overrides `resources\bin` and PATH) |
| `LIP_ENGINE_PY` | Python to use for the model code (default `ml\.venv\Scripts\python.exe`) |
| `LIP_PROFILE_DIR` | Use this folder as the profile instead of the active one |
| `LIP_DATA_DIR` | Where `profiles\` lives (default: the project folder, or `%APPDATA%\lip-recorder` in the installed app) |
| `LIP_PORT` | Port for the local server (default 5173) |
| `LIP_SNAP_MARGIN` | How eagerly a read snaps to one of your practised phrases (default 2.5, lower is stricter, -9 turns it off) |
| `LIP_TTA` | Crop offsets averaged when reading, 1 to 3 (default 3, 1 is fastest) |
| `WHISPER_CLI`, `WHISPER_MODEL`, `WHISPER_MODELS` | Only for transcribing videos where someone speaks, see [labeling](labeling.md) |

## Troubleshooting

- **The box says it cannot start.** The model files are missing. Run the `export_onnx.py --download` step again, or let the installed app finish its first-launch download.
- **The first launch download stopped.** Check your connection and start the app again.
- **Windows SmartScreen blocks the installer.** The installer is not signed yet. Click **More info**, then **Run anyway**. To check the file first, compare `Get-FileHash .\Lip-Recorder-Setup-<version>.exe -Algorithm SHA256` with the SHA-256 shown for it on the release page.
- **Nothing is typed.** Typing is blocked into apps running as administrator, and while Lip Recorder itself is in front. Click the app you want first.
- **Ctrl+Alt+L does nothing.** Another app may already use it. Change the keys in `electron\live.js`.
- **Camera in use.** Close other apps that use the camera. Closing the Lip Recorder window releases it.
- **The face is not found.** Sit about an arm's length away, light your face from the front, and keep your head roughly in frame.
- **No update is offered.** Use **Check for updates** in the sidebar. If it says it could not reach GitHub, you are offline or a firewall is blocking `api.github.com`.
