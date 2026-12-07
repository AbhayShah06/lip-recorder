# Ask your AI: prompts

These are the same prompts as the **Ask your AI** page and the panels in the app. Copy one, fill in the parts in [brackets], and paste it into the chat or coding assistant you use. Nothing is sent from the app.

Prompts that mention the project folder are meant for a coding assistant opened in your clone of this repository. The others work in any chat.

## Live mode is not working

Nothing is typed, the box does not appear, or the camera will not start.

```text
I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.

Ground rules:
- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.
- Keep the existing style and make small changes.
- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.
- Tell me what you changed, which files, and how to undo it.

Task: live mode is not working for me. Here is what happens:

[describe it: what you pressed, what you expected, what you saw]

Please find out why. Start with electron/live.js (hotkeys and the overlay), live/worker.py and live/engine.py (the engine), and live/typer.py (typing into other apps). Check for: a hotkey already used by another app, the camera being held by another program, Windows blocking typing into an app that runs as administrator, and the log file live-worker.log in my profile folder. Explain the cause first, then fix it.
```

## Tune how live mode listens

Phrases get cut in half, first words go missing, or it reacts to every twitch.

```text
I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.

Ground rules:
- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.
- Keep the existing style and make small changes.
- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.
- Tell me what you changed, which files, and how to undo it.

Task: help me tune how live mode decides where a phrase starts and ends. The settings are in live/config.json and (per profile) live.json: start_s, end_s, min_phrase_s, pad_s, lead_pad_s, motion_threshold. The logic is in live/vad.py and live/engine.py.

What I see:

[for example: sentences split in the middle, the first word is missing, short words are ignored, it types too late]

Suggest the smallest setting changes that would fix it, say what each costs (usually delay), and only then apply them.
```

## Change the hotkeys

Another app already uses Ctrl+Alt+L, or you want different keys.

```text
I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.

Ground rules:
- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.
- Keep the existing style and make small changes.
- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.
- Tell me what you changed, which files, and how to undo it.

Task: change the global hotkeys. They are registered in electron/live.js (start/stop, typing on/off, kill switch, and Esc while the box is open). The text shown to the user is in electron/main.js, electron/overlay.html and public/live.html.

I want: [which action should use which keys]

Check that the new keys are not commonly taken by Windows or by popular apps, update every place that mentions them, and keep Esc only active while the box is on screen.
```

## Explain my accuracy and what to do next

Paste the numbers from the Model tab and get a plain plan.

```text
I use Lip Recorder, a silent lip-reading app that learns from my own recordings. Here are the numbers from its Model tab and a few examples of what it got wrong:

[paste: number of clips, held-out word error rate, stock-model word error rate, and 5 to 10 lines like "I said -> it typed"]

Explain in plain language what the numbers mean for me, which kinds of mistakes are normal for lip reading (many words look the same on the lips), and which are fixable. Then give me a short, ordered plan: what to record next, which phrases to practise, and which settings to leave alone. Be honest about limits. Background: a small personal adapter is trained on top of a frozen pretrained model, the more of my own clips the better, and phrases I practise are snapped to exactly. Details are in docs/experiments.md in the project.
```

## Write practice phrases in my voice

Works best from a chat where you dictate to the AI a lot.

```text
I am building a personal silent lip-reading model that learns from sentences I mouth silently. I need a large list of sentences that sound like ME.

Look back through this whole conversation and find the messages I sent by voice dictation. Voice messages usually have run-on sentences, filler words, restarts mid-thought, missing or odd punctuation, speech-recognition mistakes, and a casual, impatient, conversational tone. Messages I typed are usually cleaner and shorter. Judge each message yourself and use only the voice ones as your model of how I talk.

Then write 150 NEW sentences in exactly that voice: how I would say things out loud to an AI assistant or at work. They must sound like real speech, not writing.

Rules:
- One sentence per line. No numbering, bullets or quotes.
- 4 to 16 words each, a mix of short and medium.
- Normal punctuation and capitalization. Do not copy my speech-recognition errors.
- Cover instructions to an AI, questions, reactions (agreeing, correcting, pushing back), small talk, scheduling, work updates, and anything else I commonly talk about in this conversation.
- Draw on the topics, vocabulary and phrasing I actually use here.
- Use plain, common words. Avoid long numbers, URLs, code and emoji.
- No duplicates, and do not repeat my messages word for word.
```

## List my names, places and jargon

Proper nouns are the hardest thing for lip reading. Give it a head start.

```text
I am building a personal lip-reading model. It needs to recognise the proper nouns I say most so it does not mistake them for common words. I live in Canada or the US.

Look through everything you know about me from our conversations and give me EXACTLY 40 brand, product, app and tool names that I mention most often or am likely to mention. Fill any remaining spots with the most common ones for someone like me.

Rules:
- Exactly 40 items.
- Plain letters only, no emoji, accents or punctuation inside a name.
- Output ONE single line of plain text, items separated by commas. No numbering, bullets, quotes, headings or explanation.

Exact output format: Item one, Item two, Item three, and so on
```

## Make a shared word pack

A pack is a plain text list (cities, brands, a hobby) that helps everyone using the app.

```text
I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.

Ground rules:
- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.
- Keep the existing style and make small changes.
- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.
- Tell me what you changed, which files, and how to undo it.

Task: add a vocabulary pack to ml/vocab/packs/. Look at the existing files there first: one term per line, and a line starting with "#T" is a sentence template with {} where the term goes. Packs are shared with everyone, so they must not contain anything personal or private.

The pack should cover: [for example: Australian cities, programming languages, car brands]

Use plain letters only, no accents or punctuation, about 60 to 150 terms, avoid pairs that look identical on the lips when one of them is rare. Then run the tests.
```

## Help me check flagged clips

The self-check lists clips whose label may be wrong.

```text
I use a silent lip-reading app. Its self-check flagged some of my training clips as possibly mislabelled. For each one I have the text I was asked to say and what the model thinks it saw:

[paste the flagged clips: "label -> model reading"]

For each, tell me whether it is more likely that I misread the prompt, skipped part of it, or that the model is just weak on those words. Tell me which to delete, which to relabel (and to what), and which to keep. Keep it to one line per clip.
```

## Try a different lip-reading model

Swap the pretrained encoder for another one.

```text
I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.

Ground rules:
- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.
- Keep the existing style and make small changes.
- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.
- Tell me what you changed, which files, and how to undo it.

Task: help me try a different pretrained visual speech model in place of the current one. Read docs/models.md, ml/encoder.py, ml/export_onnx.py and ml/train_residual.py. The rest of the app only needs: video in, a sequence of feature vectors out (currently 768 numbers per frame at 25 fps), and a CTC head with a token list.

The model I want to try: [name or link]

First check the licence and whether it can run on CPU at a usable speed. Then say what has to change (feature size, tokens, mouth crop) and make the change behind a setting so the current model still works. Compare both on my held-out clips with ml/benchmark.py.
```

## Port to macOS or Linux

Typing, paths and the installer are Windows-only today.

```text
I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.

Ground rules:
- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.
- Keep the existing style and make small changes.
- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.
- Tell me what you changed, which files, and how to undo it.

Task: make this run on [macOS / Linux]. The Windows-specific parts are live/typer.py (SendInput), the .venv/Scripts paths, resources/bin/ffmpeg.exe, camera permission checks in live/capture.py and the NSIS installer settings in package.json. List every place that assumes Windows, then change them one at a time with a clean fallback so Windows keeps working.
```

## Add something I describe

A blank prompt with the project rules filled in.

```text
I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.

Ground rules:
- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.
- Keep the existing style and make small changes.
- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.
- Tell me what you changed, which files, and how to undo it.

Task: [describe what you want. For example: "show the last 10 phrases in the tray menu", or "send the typed text to a different app by default".]

Before writing code, tell me which files you plan to touch and what could break.
```
