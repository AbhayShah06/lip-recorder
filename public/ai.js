/* "Ask your AI": ready-made prompts you can paste into any chat or coding assistant. Nothing is sent anywhere from here:
   the buttons only copy text to your clipboard. Needs nav.js (AX). Mount with <div data-ai="live,debug"></div>. */
(function () {
  'use strict';
  var PRIMER = 'I am working on Lip Recorder, an open-source app that reads silent lip movements from a webcam and types them where my cursor is. ' +
    'The project folder is the one open in this session. Read README.md and docs/architecture.md before changing anything.\n\n' +
    'Ground rules:\n' +
    '- Recordings, clips, trained models and settings live under profiles/ and never leave this computer. Do not upload, print or commit them, and do not add network calls.\n' +
    '- Keep the existing style and make small changes.\n' +
    '- Run the tests when you are done: node test-server.mjs, and (in ml/.venv) python -m pytest -q ml, then python -m pytest -q live.\n' +
    '- Tell me what you changed, which files, and how to undo it.';

  var P = [
    { id: 'live-debug', where: ['live'], title: 'Live mode is not working', note: 'Nothing is typed, the box does not appear, or the camera will not start.',
      body: function () { return PRIMER + '\n\nTask: live mode is not working for me. Here is what happens:\n\n[describe it: what you pressed, what you expected, what you saw]\n\n' +
        'Please find out why. Start with electron/live.js (hotkeys and the overlay), live/worker.py and live/engine.py (the engine), and live/typer.py (typing into other apps). ' +
        'Check for: a hotkey already used by another app, the camera being held by another program, Windows blocking typing into an app that runs as administrator, ' +
        'and the log file live-worker.log in my profile folder. Explain the cause first, then fix it.'; } },
    { id: 'live-tune', where: ['live', 'model'], title: 'Tune how live mode listens', note: 'Phrases get cut in half, first words go missing, or it reacts to every twitch.',
      body: function () { return PRIMER + '\n\nTask: help me tune how live mode decides where a phrase starts and ends. The settings are in live/config.json and (per profile) live.json: ' +
        'start_s, end_s, min_phrase_s, pad_s, lead_pad_s, motion_threshold. The logic is in live/vad.py and live/engine.py.\n\nWhat I see:\n\n[for example: sentences split in the middle, the first word is missing, short words are ignored, it types too late]\n\n' +
        'Suggest the smallest setting changes that would fix it, say what each costs (usually delay), and only then apply them.'; } },
    { id: 'hotkey', where: ['live'], title: 'Change the hotkeys', note: 'Another app already uses Ctrl+Alt+L, or you want different keys.',
      body: function () { return PRIMER + '\n\nTask: change the global hotkeys. They are registered in electron/live.js (start/stop, typing on/off, kill switch, and Esc while the box is open). The text shown to the user is in electron/main.js, electron/overlay.html and public/live.html.\n\n' +
        'I want: [which action should use which keys]\n\nCheck that the new keys are not commonly taken by Windows or by popular apps, update every place that mentions them, and keep Esc only active while the box is on screen.'; } },
    { id: 'accuracy', where: ['model', 'review', 'train'], title: 'Explain my accuracy and what to do next', note: 'Paste the numbers from the Model tab and get a plain plan.',
      body: function () { return 'I use Lip Recorder, a silent lip-reading app that learns from my own recordings. Here are the numbers from its Model tab and a few examples of what it got wrong:\n\n' +
        '[paste: number of clips, held-out word error rate, stock-model word error rate, and 5 to 10 lines like "I said -> it typed"]\n\n' +
        'Explain in plain language what the numbers mean for me, which kinds of mistakes are normal for lip reading (many words look the same on the lips), and which are fixable. ' +
        'Then give me a short, ordered plan: what to record next, which phrases to practise, and which settings to leave alone. Be honest about limits. ' +
        'Background: a small personal adapter is trained on top of a frozen pretrained model, the more of my own clips the better, and phrases I practise are snapped to exactly. Details are in docs/experiments.md in the project.'; } },
    { id: 'phrases', where: ['train', 'model'], title: 'Write practice phrases in my voice', note: 'Works best from a chat where you dictate to the AI a lot.',
      body: function () { return (window.AXW && AXW.phrasePrompt) ? AXW.phrasePrompt() : 'Write 150 short sentences, 4 to 16 words each, one per line, that sound like how I speak to an AI assistant or at work. No numbering, no quotes.'; } },
    { id: 'words', where: ['train', 'model'], title: 'List my names, places and jargon', note: 'Proper nouns are the hardest thing for lip reading. Give it a head start.',
      body: function () { return (window.AXW && AXW.kindPrompt) ? AXW.kindPrompt('brands') : 'List 40 brand, app and tool names I mention most often, comma separated, one line, no explanation.'; } },
    { id: 'vocab-pack', where: ['model', 'train'], title: 'Make a shared word pack', note: 'A pack is a plain text list (cities, brands, a hobby) that helps everyone using the app.',
      body: function () { return PRIMER + '\n\nTask: add a vocabulary pack to ml/vocab/packs/. Look at the existing files there first: one term per line, and a line starting with "#T" is a sentence template with {} where the term goes. ' +
        'Packs are shared with everyone, so they must not contain anything personal or private.\n\nThe pack should cover: [for example: Australian cities, programming languages, car brands]\n\n' +
        'Use plain letters only, no accents or punctuation, about 60 to 150 terms, avoid pairs that look identical on the lips when one of them is rare. Then run the tests.'; } },
    { id: 'review-clips', where: ['review'], title: 'Help me check flagged clips', note: 'The self-check lists clips whose label may be wrong.',
      body: function () { return 'I use a silent lip-reading app. Its self-check flagged some of my training clips as possibly mislabelled. For each one I have the text I was asked to say and what the model thinks it saw:\n\n' +
        '[paste the flagged clips: "label -> model reading"]\n\nFor each, tell me whether it is more likely that I misread the prompt, skipped part of it, or that the model is just weak on those words. ' +
        'Tell me which to delete, which to relabel (and to what), and which to keep. Keep it to one line per clip.'; } },
    { id: 'new-model', where: ['model'], title: 'Try a different lip-reading model', note: 'Swap the pretrained encoder for another one.',
      body: function () { return PRIMER + '\n\nTask: help me try a different pretrained visual speech model in place of the current one. Read docs/models.md, ml/encoder.py, ml/export_onnx.py and ml/train_residual.py. ' +
        'The rest of the app only needs: video in, a sequence of feature vectors out (currently 768 numbers per frame at 25 fps), and a CTC head with a token list.\n\nThe model I want to try: [name or link]\n\n' +
        'First check the licence and whether it can run on CPU at a usable speed. Then say what has to change (feature size, tokens, mouth crop) and make the change behind a setting so the current model still works. Compare both on my held-out clips with ml/benchmark.py.'; } },
    { id: 'port', where: [], title: 'Port to macOS or Linux', note: 'Typing, paths and the installer are Windows-only today.',
      body: function () { return PRIMER + '\n\nTask: make this run on [macOS / Linux]. The Windows-specific parts are live/typer.py (SendInput), the .venv/Scripts paths, resources/bin/ffmpeg.exe, camera permission checks in live/capture.py and the NSIS installer settings in package.json. ' +
        'List every place that assumes Windows, then change them one at a time with a clean fallback so Windows keeps working.'; } },
    { id: 'feature', where: [], title: 'Add something I describe', note: 'A blank prompt with the project rules filled in.',
      body: function () { return PRIMER + '\n\nTask: [describe what you want. For example: "show the last 10 phrases in the tray menu", or "send the typed text to a different app by default".]\n\nBefore writing code, tell me which files you plan to touch and what could break.'; } }
  ];

  function copy(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) return navigator.clipboard.writeText(text);
    return new Promise(function (ok, no) {
      try { var t = document.createElement('textarea'); t.value = text; t.style.position = 'fixed'; t.style.opacity = '0'; document.body.appendChild(t); t.select();
        var r = document.execCommand('copy'); document.body.removeChild(t); r ? ok() : no(new Error('copy failed')); } catch (e) { no(e); }
    });
  }
  function toast(m) { try { AX.toast(m); } catch (e) {} }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function get(id) { return P.filter(function (p) { return p.id === id; })[0]; }
  function forWhere(w) { return P.filter(function (p) { return p.where.indexOf(w) >= 0; }); }

  function mount(el) {
    var ids = (el.getAttribute('data-ai') || '').split(',').map(function (s) { return s.trim(); }).filter(Boolean);
    var list = ids.map(function (x) { return get(x) || null; }).filter(Boolean);
    if (!list.length) return;
    var d = document.createElement('details'); d.className = 'card';
    d.innerHTML = '<summary style="cursor:pointer;min-height:32px;display:flex;align-items:center;font-weight:600">Ask your AI</summary>' +
      '<p class="meta" style="margin:var(--s2) 0 var(--s3)">Pick a task, copy the prompt, and paste it into the chat or coding assistant you already use. Nothing is sent from here. <a href="/ai.html">See all prompts</a></p>' +
      '<div class="row" style="align-items:center"><select aria-label="What do you need help with"></select><button class="primary" type="button">Copy prompt</button></div>' +
      '<p class="meta" style="margin-top:var(--s2)"></p>';
    var sel = d.querySelector('select'), btn = d.querySelector('button'), note = d.querySelector('p.meta:last-child');
    list.forEach(function (p) { var o = document.createElement('option'); o.value = p.id; o.textContent = p.title; sel.appendChild(o); });
    var show = function () { note.textContent = get(sel.value).note; };
    sel.onchange = show; show();
    btn.onclick = function () { var p = get(sel.value); copy(p.body()).then(function () { toast('Prompt copied'); }, function () { toast('Could not copy. Open the prompts page and copy it by hand.'); }); };
    el.appendChild(d);
  }

  function page(el) {
    P.forEach(function (p) {
      var s = document.createElement('section'); s.className = 'card';
      s.innerHTML = '<h2>' + esc(p.title) + '</h2><p class="meta">' + esc(p.note) + '</p>' +
        '<textarea readonly rows="7" aria-label="' + esc(p.title) + ' prompt" style="width:100%;margin:var(--s3) 0"></textarea><button class="primary" type="button">Copy prompt</button>';
      s.querySelector('textarea').value = p.body();
      s.querySelector('button').onclick = function () { copy(p.body()).then(function () { toast('Prompt copied'); }, function () { s.querySelector('textarea').select(); toast('Press Ctrl+C to copy'); }); };
      el.appendChild(s);
    });
  }

  window.AXAI = { prompts: P, forWhere: forWhere, mount: mount, page: page };
  document.addEventListener('DOMContentLoaded', function () {
    [].forEach.call(document.querySelectorAll('[data-ai]'), mount);
    var all = document.getElementById('aiAll'); if (all) page(all);
  });
})();
