# Using Lip Recorder

## The tabs

- **Train** shows phrases one at a time. Press Space to start (after a short countdown), mouth the phrase silently at the camera, press Space to stop. Your own phrases come first, then generic ones. S skips, B goes back, R redoes the last take, Esc cancels.
- **Record** is for free talking, scripted takes and silent free-form takes. Recording audio is off by default.
- **Live** shows the hotkeys, the settings for live mode, a test box that shows exactly what the model reads, and the phrases it typed recently. Fix a wrong one there and it becomes a training clip.
- **Model** shows how much you have trained, the level bar, held-out accuracy and the retrain button. Words and phrases you add here help on names and jargon.
- **More tools**: *Transcribe a video* reads silent videos you drop in, *Check labels* shows clips the self-check thinks were labelled wrongly, *Ask your AI* has ready-made prompts.

## Training

The model starts from a general lip-reading model and learns your face. What helps most, in order:

1. **More clips of you.** There is no setting that beats this. 100 clips is the least that does anything, 400 is noticeably better.
2. **Phrases you will really say.** Add them on the Model or Train tab ("My words"). Phrases you have practised snap to exactly, which is where it is most accurate.
3. **Names, places and jargon.** Add them as words. The shared word packs (cities, countries, brands) in `ml/vocab/packs/` are used automatically.
4. **A consistent setup.** Same camera, same distance, similar light. Retrain if you move your desk.

Retraining runs by itself after every 20 new clips (you can turn that off on the Model tab). It labels the new takes, builds features, trains five small models, checks them on clips it set aside, and installs the result only if it beats the pretrained model. It takes about 4 minutes.

## Live mode

- **Ctrl+Alt+L** starts and stops listening, from any app. A small box appears and never takes focus.
- **Esc** closes the box. If it was listening, it cancels and types nothing. It only works while the box is open, so Esc behaves normally in other apps otherwise.
- **Ctrl+Alt+T** pauses or resumes typing. With typing off the words only show in the box.
- **Ctrl+Alt+K** is a kill switch: stops typing and releases the camera now.

Mouth a phrase, then pause for about a second. The text appears one to two seconds later. It never types Enter or Tab. If a phrase gets cut in half or the first word goes missing, see "Tune how live mode listens" in [ai-prompts.md](ai-prompts.md), or edit `live\config.json`.

## Your data

Everything for one person lives in `profiles\<name>\`. In a checkout that is the project folder. In the installed app it is `%APPDATA%\lip-recorder\profiles\`.

| Folder or file | What it holds |
|---|---|
| `data\` | Raw recordings and a small JSON file for each |
| `dataset\` | Clips cut from the recordings, and `manifest.jsonl` |
| `cache\` | Mouth crops and model features (can be rebuilt) |
| `models\` | Your trained adapters |
| `live-captures\` | The clips saved from live use |
| `personal-phrases.txt`, `hotwords.txt` | Your phrases and words, plain text, edit freely |

This folder is never committed. To start over, delete it or make a new profile from the sidebar.

## Updates

The installed app looks for a newer version on GitHub when it starts, when its window comes back to the front, and about every six hours. If one is published, a box appears at the bottom left.

- **Download** saves the installer to `%APPDATA%\lip-recorder\updates` and checks its SHA-256 before anything else happens. A mismatch is deleted and never opened.
- **Open installer** starts the Windows installer. Nothing is installed until you go through it.
- **Later** hides the box for that version.
- **Check for updates** in the sidebar checks now and says when you are up to date or when GitHub cannot be reached.

Once the new version is running, its installer file is removed from the updates folder.

## Tips

- Mouth the words with your lips. Thinking them is not enough.
- Keep it natural. The model learns what you do consistently, so slightly exaggerated but steady works better than a different style each time.
- Short phrases are harder than longer ones with context. "Give me a second" is harder than "give me a second to look at that".
