/* "My words": shared helpers for Model + Train. Needs nav.js (AX). */
(function () {
  'use strict';
  var parse = function (text) {
    return String(text || '').split(/[,;\n]+/).map(function (s) { return s.trim().replace(/^["'\-\s]+|["'.\s]+$/g, '').replace(/[^\x20-\x7E]/g, '').replace(/#/g, '').slice(0, 60).trim(); }).filter(Boolean);
  };
  var autoprompt = function (company, role) {
    var co = company || '[your company]', r = role || '[your role]';
    return 'I am building a personal lip-reading model that reads silent speech. It is trained on one person only, so it needs to recognise the specialised vocabulary that person says most. I work at ' + co + ' as ' + r + '.\n\n' +
      'Give me EXACTLY 10 words or short terms (two words at most each) that someone in this role says most often and that are distinctive to the field: industry jargon, acronyms, tools, process or deal terms, and product or company names.\n\n' +
      'Rules:\n- Exactly 10 items. Not 9, not 11.\n- Skip everyday words such as meeting, email, project or team. Only terms that are specific to this work.\n' +
      '- Avoid pairs that look nearly identical when mouthed (for example do not list both "pre-seed" and "pre-money" unless both are essential).\n' +
      '- Mix the kinds: about 3 core field terms, 3 acronyms or abbreviations, 2 tools or products, and 2 company, fund or industry names.\n' +
      '- Output one single line of plain text with the items separated by commas. No numbering, bullets, quotes, headings or explanation.\n\n' +
      'Exact output format: Term one, Term two, Term three, Term four, Term five, Term six, Term seven, Term eight, Term nine, Term ten';
  };
  var KINDS = { jobs: 'Jargon for my job (10)', cities: 'Cities I mention (40)', countries: 'Countries and regions (40)', brands: 'Brands, apps and tools (40)', orgs: 'Companies, schools and places I talk about (40)', names: 'People I talk about most (30)' };
  var kindPrompt = function (kind, company, role) {
    if (kind === 'jobs' || !KINDS[kind]) return autoprompt(company, role);
    var what = { cities: 'cities and towns', countries: 'countries, provinces, states and regions', brands: 'brand, product, app and tool names', orgs: 'company, school, club and place names', names: 'first names of people' }[kind], n = kind === 'names' ? 30 : 40;
    var me = company ? ' I work at ' + company + (role ? ' as ' + role : '') + '.' : '';
    return `I am building a personal lip-reading model. It needs to recognise the proper nouns I say most so it does not mistake them for common words. I live in Canada or the US.${me}

Look through everything you know about me from our conversations and give me EXACTLY ${n} ${what} that I mention most often or am likely to mention. Fill any remaining spots with the most common ones for someone like me.

Rules:
- Exactly ${n} items.
- Plain letters only, no emoji, accents or punctuation inside a name.
- Output ONE single line of plain text, items separated by commas. No numbering, bullets, quotes, headings or explanation.

Exact output format: Item one, Item two, Item three, and so on`;
  };
  var get = function () { return AX.api('/api/words'); };
  var update = function (add, remove, makePhrases) { return AX.api('/api/words', { method: 'POST', json: { add: add || [], remove: remove || [], make_phrases: makePhrases !== false } }); };
  var summary = function (r) {
    var p = [];
    if (r.added) p.push('Added ' + r.added + (r.added === 1 ? ' word' : ' words'));
    if (r.phrases_added) p.push(r.phrases_added + (r.phrases_added === 1 ? ' practice phrase' : ' practice phrases'));
    if (r.removed) p.push('Removed ' + r.removed);
    if (r.skipped) p.push(r.skipped + ' not added (limit 200)');
    return p.join(', ') || 'Nothing new to add';
  };
  var phrasePrompt = function () {
    return `I am building a personal silent lip-reading model that learns from sentences I mouth silently. I need a large list of sentences that sound like ME.

Look back through this whole conversation and find the messages I sent by voice dictation. Voice messages usually have run-on sentences, filler words, restarts mid-thought, missing or odd punctuation, speech-recognition mistakes, and a casual, impatient, conversational tone. Messages I typed are usually cleaner and shorter. Judge each message yourself and use only the voice ones as your model of how I talk.

Then write 150 NEW sentences in exactly that voice: how I would say things out loud to an AI assistant or at work. They must sound like real speech, not writing.

Rules:
- One sentence per line. No numbering, bullets or quotes.
- 4 to 16 words each, a mix of short and medium.
- Normal punctuation and capitalization. Do not copy my speech-recognition errors.
- Cover instructions to an AI, questions, reactions (agreeing, correcting, pushing back), small talk, scheduling, work updates, and anything else I commonly talk about in this conversation.
- Draw on the topics, vocabulary and phrasing I actually use here.
- Use plain, common words. Avoid long numbers, URLs, code and emoji.
- No duplicates, and do not repeat my messages word for word.`;
  };
  var addPhrases = function (list) { return AX.api('/api/phrases', { method: 'POST', json: { add: list } }); };
  window.AXW = { KINDS: KINDS, kindPrompt: kindPrompt, phrasePrompt: phrasePrompt, addPhrases: addPhrases, parse: parse, autoprompt: autoprompt, get: get, update: update, summary: summary, CAP: 200 };
})();
