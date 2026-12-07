# Lip Recorder

Mouth words silently at your webcam and have them typed where your cursor is. Your recordings and models stay on your PC. The camera is the only input, and nothing you record is uploaded.

It is a personal project. It works best on phrases you have practised, and it is rough on new sentences. Read [How well does it work](#how-well-does-it-work) before you decide whether it is for you.

- Windows 10 or 11 only for now
- One global hotkey (Ctrl+Alt+L) starts and stops listening, from any app
- Learns from your own recordings: record phrases, retrain in a few minutes, repeat
- Never presses Enter or Tab, so nothing gets sent until you send it

> **What to expect**
>
> - The first launch downloads about 1 GB of components. It takes 5 to 10 minutes and happens once.
> - It needs about 10 minutes of your own recordings before it is useful.
> - The stock model alone gets about 72% of words wrong. It gets much better once it has learned your face, and it is best on phrases you practise.

## Install (Windows)

1. Go to the [Releases page](https://github.com/AbhayShah06/lip-recorder/releases) and download `Lip-Recorder-Setup-<version>.exe` from the newest release.
2. Run it. Windows SmartScreen may warn that the app is not recognised, because the installer is not signed yet. Click **More info**, then **Run anyway**.
3. Lip Recorder starts when the install finishes. The first launch downloads about 1 GB of components (the lip-reading model, the face model and ffmpeg). This takes 5 to 10 minutes and happens once. Keep the PC connected to the internet until it finishes.
4. The first-run screen asks for a name and your usual words, then runs a camera check. After that you land on the **Train** tab. Read the phrases there silently to the camera to start training.

You do not need Python, Node.js or ffmpeg for this route.

The installer needs no administrator rights. It installs for your user account only.

### Check the file

If you want to confirm the download, run this in PowerShell and compare the result with the SHA-256 shown for the file on the release page:

```powershell
Get-FileHash .\Lip-Recorder-Setup-0.2.1.exe -Algorithm SHA256
```

## Developer setup

Use this if you want to work on the code or run from a checkout. You need Windows, [Node.js](https://nodejs.org) 22 or newer, [Python](https://www.python.org) 3.12, and a webcam.

```powershell
git clone https://github.com/AbhayShah06/lip-recorder
cd lip-recorder
npm install
python -m venv ml\.venv
ml\.venv\Scripts\pip install -r ml\requirements.txt
ml\.venv\Scripts\python ml\export_onnx.py --download
npm start
```

The `export_onnx.py --download` step fetches the lip-reading model, the face model and ffmpeg, and checks each one against a known hash. You do not need to install ffmpeg yourself. More detail and troubleshooting: [docs/setup.md](docs/setup.md).

## How it works

1. A pretrained lip-reading model (Auto-AVSR, run through ONNX on the CPU) turns mouth video into a sequence of features.
2. A small adapter trained on your own clips fixes it for your face and your webcam. Five of them are averaged.
3. A word-level language model and a list of your own phrases clean up the result. If what it read is almost one of your practised phrases, it snaps to that phrase.
4. The text is typed into whatever window has focus.

Details are in [docs/architecture.md](docs/architecture.md).

## How well does it work

Honest numbers, from one person with about 430 short clips:

| | Word error rate |
|---|---|
| Pretrained model alone | about 72% |
| After training on your clips | about 65% on held-out clips |
| With the language model, sentences it has not seen | about 60% |
| Phrases you have practised | about 10% |

In a small hand test of seven new sentences, about a third of the words were wrong. Lip reading is hard because many sounds look the same on the lips ("by" and "back", "sent" and "send"), so expect to fix words. The more of your own clips you add, the better it gets. [docs/experiments.md](docs/experiments.md) lists what helped and what did not.

It works best as a way to type your usual phrases, names and commands, and less well as free dictation.

## Using it

1. Open the **Train** tab and read phrases silently, mouthing them to the camera. About 10 minutes gets you started. 100 clips is a bare minimum.
2. The app retrains by itself every 20 new clips. You can also press **Retrain now** on the **Model** tab.
3. Press **Ctrl+Alt+L** in any app, mouth a phrase, pause for a second. The text appears after a moment. Press it again to stop. **Esc** closes the little box.

More in [docs/usage.md](docs/usage.md).

## Updates

The app checks the public release list on GitHub when it starts, when you bring its window back to the front, and about every six hours. The check runs in the background and never holds up the app.

When a newer version is published, a box appears at the bottom left. Nothing is installed without you:

- **Download** fetches the installer into `%APPDATA%\lip-recorder\updates` and checks its SHA-256 against the value GitHub publishes. A file that does not match is deleted and never opened.
- **Open installer** starts the Windows installer. Windows asks before it changes anything.
- **Later** hides the box for that version. You can still check by hand with **Check for updates** in the sidebar.

Pre-releases are offered as well, in version order. Once the new version is running, its installer file is deleted. Older installer files are deleted too. The app reads only the public release list and downloads only the file you chose.

## Uninstall

1. Open **Settings > Apps > Installed apps**, find **Lip Recorder**, choose **Uninstall**.
2. The uninstaller asks whether to delete your recordings, profiles and trained models too. The default is **No**, which keeps them. Answer **Yes** only if you want them gone for good.

Where things live:

| What | Where |
|---|---|
| The app | Your user profile, chosen at install time (the default is under `%LOCALAPPDATA%\Programs`) |
| Recordings, profiles, trained models, settings | `%APPDATA%\lip-recorder` |
| Downloaded components (about 1 GB) | `%LOCALAPPDATA%\lip-recorder-engine` |
| Downloaded updates | `%APPDATA%\lip-recorder\updates` |

The uninstaller does not remove the components folder. Delete `%LOCALAPPDATA%\lip-recorder-engine` yourself if you want the disk space back.

## Privacy

Everything you record stays on your computer. The server only listens on 127.0.0.1, so other PCs on your network cannot reach it. Your recordings, trained models and settings live in your profile folder (see Uninstall above), never in git. Recording is silent by default (no microphone).

The app talks to the internet in three cases only: the one-off setup download, the update check against the public GitHub release list, and a download you start yourself from the update box. The update check sends nothing about you or your recordings beyond the ordinary request to GitHub.

## Make it yours

The app has an **Ask your AI** section on several pages, with ready-made prompts you can paste into a chat or coding assistant: write practice phrases in your voice, list your own names and jargon, tune how it listens, change the hotkeys, add a word pack, try a different model. They only copy text to your clipboard. The same prompts are in [docs/ai-prompts.md](docs/ai-prompts.md).

## Tests

```powershell
node test-server.mjs
node tools/test-updater.mjs
ml\.venv\Scripts\python -m pytest -q ml
ml\.venv\Scripts\python -m pytest -q live
```

## Licence

The code is MIT, see [LICENSE](LICENSE). The pretrained model it downloads is for research and non-commercial use only, see [docs/models.md](docs/models.md). Do not ship it in a commercial product.
