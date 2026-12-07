# Architecture

```
webcam -> frames -> motion detector -> phrase clip -> mouth crop -> encoder -> adapters x5 -> decoder -> typed text
                                                     (MediaPipe)    (ONNX)    (PyTorch)     (LM + phrase snap)
```

## Folders

| Path | What is in it |
|---|---|
| `electron/` | Desktop shell. `main.js` runs the server in-process, the window and the tray. `live.js` registers the global hotkeys, shows the overlay and starts the Python worker. |
| `server.mjs` | Local HTTP API on 127.0.0.1: recordings, review, model build jobs, live status. Also serves `public/`. |
| `public/` | The UI pages (plain HTML, CSS and JS, no framework). `nav.js` is shared by all pages. `ai.js` holds the "Ask your AI" prompts. |
| `paths.mjs`, `health.mjs` | Where profile files live, and the checks behind the health page. |
| `label.mjs` | Turns raw takes into clips with ffmpeg and writes `manifest.jsonl`. |
| `live/` | The live engine: `worker.py` (JSON lines over stdin and stdout), `engine.py` (phrase loop), `vad.py` (motion based start and end), `capture.py` (camera), `typer.py` (SendInput), `model.py` (loads the trained model and decodes). |
| `ml/` | Training and decoding code: `mouth.py` (face and mouth crop), `encoder.py` (ONNX encoder), `train_residual.py` (adapter training), `ctc_lm.py` (language model, phrase snap), `refine.py` (the retrain pipeline), `audit.py` (clip self-check), `doctor.py` (health checks). |
| `ml/vocab/` | Shared word lists: `hotwords.txt` and `packs/`. |
| `prompts/` | The phrases shown on the Train tab. |
| `docs/` | These docs. |
| `tools/` | Small developer scripts (self-check, restart). |

## Live reading

1. `capture.py` reads frames into a rolling buffer. `vad.py` measures frame-to-frame motion in the lower face and decides when a phrase starts (about a quarter second of motion) and ends (about a second of stillness).
2. The frames for the phrase, plus half a second before it (quiet first words start before motion crosses the threshold), go to `mouth.py`. It finds the face with MediaPipe, rotates it level and crops the mouth to 96x96 grey.
3. `encoder.py` runs the pretrained Auto-AVSR encoder (int8 ONNX, CPU) and returns 768 numbers per frame at 25 frames per second. This is repeated for three slightly shifted crops and the results are averaged.
4. The adapter (`train_residual.py`, class `Residual`) is a small residual block on those features followed by the pretrained CTC head. Five of them are trained from different seeds and their probabilities are averaged (`Ens`).
5. `ctc_lm.py` decodes with a word language model built from your clips, your phrases, the shared phrase list and the word packs. Then `PhraseBank.snap` replaces the result with one of your practised phrases when the video fits it almost as well.
6. `typer.py` types the text into the focused window.

## Training

`ml/refine.py` runs these steps, and the server starts it every 20 new clips:

1. `import_live.py` turns corrected live captures into clips.
2. `label.mjs` cuts new takes into clips.
3. `extract_features.py` crops mouths and runs the encoder once per clip, plus three augmented copies (speed 0.75 to 1.3, contrast, shift). Results are cached.
4. `train_residual.py --ens 5` trains five adapters for 6 epochs, checks them on clips it set aside, and installs them only if they beat the pretrained model. It then retrains on all clips and installs that.
5. `audit.py` ranks each clip's label against the model's reading and flags likely mistakes for the Review tab.

Clips are split into train, validation and test by a hash of the take id, so one recording never lands in two splits.

## Tests

- `node test-server.mjs` starts a throwaway server and checks the API, labelling, health checks and privacy rules.
- `python -m pytest -q ml` and `python -m pytest -q live` (run them one after the other) cover the decoder, trainer, live engine, voice activity detection and typing.
- `tools/selfcheck.mjs` is a broader end-to-end check.
