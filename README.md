# Lip Recorder

Mouth words silently at your webcam and have them typed where your cursor is. It runs on your own PC, uses the camera only, and never sends anything anywhere.

It is a personal project. It works best on phrases you have practised, and it is rough on new sentences. Read [How well does it work](#how-well-does-it-work) before you decide whether it is for you.

- Windows 10 or 11 only for now
- One global hotkey (Ctrl+Alt+L) starts and stops listening, from any app
- Learns from your own recordings: record phrases, retrain in a few minutes, repeat
- Never presses Enter or Tab, so nothing gets sent until you send it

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

## Setup

You need Windows, [Node.js](https://nodejs.org) 22 or newer, [Python](https://www.python.org) 3.12, a webcam, and [ffmpeg](https://ffmpeg.org) (put `ffmpeg.exe` in `resources\bin\` or on your PATH).

```powershell
git clone https://github.com/AbhayShah06/lip-recorder
cd lip-recorder
npm install
python -m venv ml\.venv
ml\.venv\Scripts\pip install -r ml\requirements.txt
ml\.venv\Scripts\python ml\export_onnx.py --download
npm start
```

The download is about 200 MB. More detail and troubleshooting: [docs/setup.md](docs/setup.md).

## Using it

1. Open the **Train** tab and read phrases silently, mouthing them to the camera. About 10 minutes gets you started. 100 clips is a bare minimum.
2. The app retrains by itself every 20 new clips. You can also press **Retrain now** on the **Model** tab.
3. Press **Ctrl+Alt+L** in any app, mouth a phrase, pause for a second. The text appears after a moment. Press it again to stop. **Esc** closes the little box.

More in [docs/usage.md](docs/usage.md).

## Privacy

Everything stays on your computer. The server only listens on 127.0.0.1. Your recordings, trained models and settings live in `profiles/`, which is excluded from git. Recording is silent by default (no microphone). The only downloads are the pretrained model and the face model during setup.

## Make it yours

The app has an **Ask your AI** section on several pages, with ready-made prompts you can paste into a chat or coding assistant: write practice phrases in your voice, list your own names and jargon, tune how it listens, change the hotkeys, add a word pack, try a different model. They only copy text to your clipboard. The same prompts are in [docs/ai-prompts.md](docs/ai-prompts.md).

## Tests

```powershell
node test-server.mjs
ml\.venv\Scripts\python -m pytest -q ml
ml\.venv\Scripts\python -m pytest -q live
```

## Licence

The code is MIT, see [LICENSE](LICENSE). The pretrained model it downloads is for research and non-commercial use only, see [docs/models.md](docs/models.md). Do not ship it in a commercial product.
