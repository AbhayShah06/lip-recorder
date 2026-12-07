# Labeling pipeline (Phase 1)

Everything runs locally; nothing is uploaded. `work/` and `dataset/` are git-ignored.

## Run

    node label.mjs [--tag local-only|cloud-safe|both] [--take <id>] [--force]

Processes every take in `data/<tag>/<date>/` with `status:"done"` that is not yet in
`dataset/<tag>/manifest.jsonl` (`--force` replaces that take's clips). Prints takes, clips,
minutes by type and the number needing review.

Engines (override with env vars): `FFMPEG`, `WHISPER_CLI` (a whisper.cpp `whisper-cli`; looked up under `resources/bin/whisper-gpu` then `resources/bin/whisper`), `WHISPER_MODEL` (path to a `ggml-*.bin` model; default is `ggml-large-v3-turbo.bin` in `WHISPER_MODELS`, or `resources/bin/whisper-models`). Whisper is only needed for takes where you speak out loud; silent training takes use the prompt you read.

## Steps per take

1. Remux webm to `work/<id>.mkv` (`-c copy`, re-encode fallback); 16 kHz mono wav.
2. `spoken-natural`: whisper (English, word timestamps) -> clips split at sentence ends and
   pauses > 0.6 s, 1.5-10 s each, 0.3 s padding. `needs_review` if mean token probability < 0.80
   or text is empty/very short.
3. Scripted takes: whole take = one clip, text = `prompt_text` (source `script`).
   `silent-free`: text = user-typed `prompt_text` (source `user-typed`); skipped if empty.
4. Clips: video only, 25 fps, original resolution, H.264 crf 18 -> `dataset/<tag>/clips/<take-id>-NNN.mp4`.

## Manifest (one JSON per line)

`clip_id, clip, take_id, take_type, tag, text, start, end, duration, source, confidence,
needs_review, approved, split` (+ `excluded` once set in review). `split` is a hash of the
take id: 80% train / 10% val / 10% test; a take's clips never span splits.

## Review

Start `node server.mjs`, open http://127.0.0.1:5173/review.html (or "Review" in the recorder header).
Needs-review clips come first. Enter = approve and next, Esc = skip, Save edit approves,
Exclude sets `excluded:true`. Filters: tag, type, needs-review only. Header shows approved/total.
Endpoints: `GET /api/review/clips`, `POST /api/review/clip/:clipId`, `GET /clip/:clipId` (Range).
Training should use only `approved:true` and not `excluded` clips.
