// Self-test: node test-server.mjs. It starts its OWN server on a free port with a temporary data folder (LIP_DATA_DIR) and a
// throwaway profile, so it can never touch your real recordings. TEST_BASE is set to that server; an outside TEST_BASE is refused
// unless TEST_ALLOW_EXTERNAL=1 (only for a server you know runs on throwaway data).
import { spawn } from 'node:child_process';
import os from 'node:os';
import http from 'node:http';
let B = '';
const ONLY = process.env.TEST_ONLY || ''; // TEST_ONLY=words runs just the throwaway-profile word tests (touches no real take data)
let fails = 0, id = null;
const step = async (name, fn) => {
  if (ONLY && !/bootstrap/.test(name) && !name.includes(ONLY)) return;
  try { await fn(); console.log('PASS', name); } catch (e) { fails++; console.log('FAIL', name, '-', e.message); }
};
const ok = (c, m) => { if (!c) throw new Error(m || 'assertion failed'); };
const j = async (p, opt = {}) => {
  const r = await fetch(B + p, opt); const t = await r.text();
  let body; try { body = JSON.parse(t); } catch { body = t; }
  return { status: r.status, body };
};
const post = (p, o) => j(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(o) });
const c1 = Buffer.from('0123456789'), c2 = Buffer.from('abcdefghij');
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const ROOT = path.dirname(fileURLToPath(import.meta.url));
const FFMPEG = (await import('./paths.mjs')).ffmpegPath(ROOT);
const NODE = process.execPath;
const cleanups = [];
const rmTree = (d) => { for (let i = 0; i < 5; i++) { try { fs.rmSync(d, { recursive: true, force: true }); return; } catch { Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 200); } } };
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
// Start a throwaway server (own temp data dir, free port). env adds/overrides settings for failure injection.
async function spawnServer(env = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lip test '));
  const e = { ...process.env, LIP_DATA_DIR: dir, LIP_PORT: '0', ...env }; delete e.LIP_PROFILE_DIR;
  const child = spawn(NODE, [path.join(ROOT, 'server.mjs')], { cwd: ROOT, windowsHide: true, env: e });
  let log = ''; child.stdout.on('data', d => { log += d; }); child.stderr.on('data', d => { log += d; });
  const port = await new Promise((res) => { const t = setTimeout(() => res(0), 20000); const iv = setInterval(() => { const m = /Recorder on http:\/\/127\.0\.0\.1:(\d+)/.exec(log); if (m) { clearInterval(iv); clearTimeout(t); res(+m[1]); } }, 50); child.on('exit', () => { clearInterval(iv); clearTimeout(t); res(0); }); });
  if (!port) { try { child.kill(); } catch {} rmTree(dir); throw new Error('test server did not start: ' + log.slice(-300)); }
  const base = 'http://127.0.0.1:' + port;
  const jj = async (p, o = {}) => { const r = await fetch(base + p, o); const t = await r.text(); let body; try { body = JSON.parse(t); } catch { body = t; } return { status: r.status, body, headers: r.headers }; };
  const stop = async () => { try { child.kill(); } catch {} await sleep(300); rmTree(dir); };
  cleanups.push(stop);
  return { base, port, dir, child, log: () => log, j: jj, post: (p, o) => jj(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(o) }), stop };
}
if (process.env.TEST_BASE && process.env.TEST_ALLOW_EXTERNAL !== '1') { console.log('Refusing TEST_BASE: this suite starts its own throwaway server so it cannot touch real recordings. (Set TEST_ALLOW_EXTERNAL=1 to override.)'); process.exit(2); }
const MAIN = process.env.TEST_BASE && process.env.TEST_ALLOW_EXTERNAL === '1' ? null : await spawnServer();
B = MAIN ? MAIN.base : process.env.TEST_BASE; process.env.TEST_BASE = B;
const TMP = MAIN ? MAIN.dir : path.join(ROOT, '.no-such-dir');
const profDir = (slug) => path.join(TMP, 'profiles', slug);
let origActive = null, slug = 'default';
// A real (2 s) webm made by ffmpeg, for tests that need a valid video.
const SYN = path.join(os.tmpdir(), 'lip-test-synthetic-' + process.pid + '.webm');
if (fs.existsSync(FFMPEG)) { const r = (await import('node:child_process')).spawnSync(FFMPEG, ['-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=320x240:rate=30', '-t', '2', '-c:v', 'libvpx', '-b:v', '200k', SYN], { windowsHide: true }); if (r.status !== 0) console.log('note: could not make a synthetic webm:', String(r.stderr).slice(0, 200)); }
const haveSyn = fs.existsSync(SYN) && fs.statSync(SYN).size > 0;
cleanups.push(async () => { try { fs.rmSync(SYN, { force: true }); } catch {} });
await step('profile bootstrap', async () => {
  const r = await j('/api/profile'); ok(r.status === 200 && Array.isArray(r.body.profiles), 'profile info');
  origActive = r.body.active ? r.body.active.slug : null;
  if (!origActive) { const a = await post('/api/profiles', { name: 'Suite User', mode: 'silent' }); ok(a.status === 200 && a.body.active.slug === 'suite-user', 'create throwaway profile: ' + JSON.stringify(a.body)); }
  ok(path.resolve(TMP).startsWith(path.resolve(os.tmpdir())) || !MAIN, 'suite data folder must be a temp folder');
  slug = (await j('/api/profile')).body.active.slug;
});
await step('onboarding and pages load', async () => {
  for (const pg of ['/', '/train.html', '/index.html', '/inbox.html', '/review.html', '/model.html', '/onboarding.html', '/app.css', '/nav.js']) { const r = await fetch(B + pg); ok(r.status === 200, pg + ' ' + r.status); await r.arrayBuffer(); }
});

await step('prompts', async () => {
  const r = await j('/api/prompts'); ok(r.status === 200 && r.body.sets.length >= 3, 'sets');
  ok(r.body.sets.every(s => s.prompts.length && !s.prompts.some(p => p.startsWith('#'))), 'prompts/comments');
  const tag = n => r.body.sets.find(s => s.name === n)?.defaultTag;
  const st = r.body.sets.find(s => s.name === 'silent-training'); ok(st && st.prompts.length >= 150 && tag('silent-training') === 'local-only', 'silent-training set');
  ok(tag('personal-prompts') === 'local-only' && tag('generic-prompts') === 'cloud-safe', 'defaultTag');
});
await step('start rejects bad tag', async () => ok((await post('/api/take/start', { tag: 'x' })).status === 400));
await step('start', async () => {
  const r = await post('/api/take/start', { tag: 'cloud-safe', type: 'test', prompt_text: 'hi' });
  ok(r.status === 200 && /^t-\d{8}-\d{6}-\d{3}$/.test(r.body.id), JSON.stringify(r.body)); id = r.body.id;
});
await step('chunks', async () => {
  for (const [c, n] of [[c1, 10], [c2, 20]]) {
    const r = await j(`/api/take/${id}/chunk`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: c });
    ok(r.status === 200 && r.body.bytes === n, JSON.stringify(r.body));
  }
});
await step('finish', async () => {
  const r = await post(`/api/take/${id}/finish`, { duration_s: 2, audio_peak_dbfs: -6 });
  ok(r.status === 200 && r.body.status === 'done' && r.body.size_bytes === 20 && r.body.duration_s === 2 && r.body.tag === 'cloud-safe', JSON.stringify(r.body));
});
await step('list', async () => {
  const r = await j('/api/takes'); const t = r.body.find?.(x => x.id === id);
  ok(r.status === 200 && t && t.size_bytes === 20 && t.tag === 'cloud-safe');
});
await step('media full + range', async () => {
  let r = await fetch(`${B}/media/${id}`); ok(r.status === 200 && r.headers.get('content-type') === 'video/webm');
  ok(Buffer.from(await r.arrayBuffer()).toString() === '0123456789abcdefghij', 'full body');
  r = await fetch(`${B}/media/${id}`, { headers: { Range: 'bytes=5-14' } });
  ok(r.status === 206 && r.headers.get('content-range') === 'bytes 5-14/20', 'status/content-range ' + r.status + ' ' + r.headers.get('content-range'));
  ok(Buffer.from(await r.arrayBuffer()).toString() === '56789abcde', 'range body');
  r = await fetch(`${B}/media/${id}`, { headers: { Range: 'bytes=15-' } }); ok(r.status === 206 && (await r.text()) === 'fghij', 'open range');
  r = await fetch(`${B}/media/${id}`, { headers: { Range: 'bytes=99-' } }); ok(r.status === 416, '416');
  await r.arrayBuffer();
});
await step('retag', async () => {
  let r = await post(`/api/take/${id}/retag`, { tag: 'local-only' }); ok(r.status === 200 && r.body.tag === 'local-only', JSON.stringify(r.body));
  r = await j('/api/takes'); ok(r.body.find(x => x.id === id)?.tag === 'local-only', 'list tag');
  const m = await fetch(`${B}/media/${id}`); ok(m.status === 200 && (await m.arrayBuffer()).byteLength === 20, 'media after retag');
  ok((await post(`/api/take/${id}/retag`, { tag: 'bad' })).status === 400, 'bad tag');
});
const { spawnSync } = await import('node:child_process');
const runLabel = (dir, env = {}) => { const e = { ...process.env, LIP_PROFILE_DIR: dir, FFMPEG, ...env }; const r = spawnSync(NODE, [path.join(ROOT, 'label.mjs'), '--json'], { env: e, encoding: 'utf8', windowsHide: true, timeout: 240000 }); let summary = null; try { summary = JSON.parse(r.stdout.trim().split(/\r?\n/).pop()).summary; } catch {} return { code: r.status, out: r.stdout, err: r.stderr, summary }; };
await step('label pipeline: a bad take does not stop the batch; review round trip', async () => {
  ok(haveSyn, 'ffmpeg could not make a synthetic video');
  const g = await post('/api/take/start', { tag: 'local-only', type: 'silent-scripted', prompt_text: 'Open the folder.' }); ok(g.status === 200, 'start');
  await j(`/api/take/${g.body.id}/chunk`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: fs.readFileSync(SYN) });
  ok((await post(`/api/take/${g.body.id}/finish`, { duration_s: 2 })).status === 200, 'finish');
  const pd = profDir(slug), r = runLabel(pd);
  // two takes exist: the 20-byte fake video (must fail) and the synthetic one (must succeed)
  ok(r.summary && r.summary.takes === 1 && r.summary.clips === 1 && r.summary.failed === 1, 'summary ' + JSON.stringify(r.summary) + r.out.slice(-300));
  ok(r.code === 1, 'exit 1 because more than 20% failed, got ' + r.code);
  const errs = fs.readFileSync(path.join(pd, 'dataset', 'local-only', 'label-errors.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
  ok(errs.length === 1 && errs[0].take_id === id && errs[0].stage === 'remux' && errs[0].reason.length > 10, 'error log ' + JSON.stringify(errs));
  const cl = fs.readdirSync(path.join(pd, 'dataset', 'local-only', 'clips'));
  ok(cl.length === 1 && cl[0].endsWith('.mp4') && !cl.some(f => f.includes('.tmp.')), 'clips ' + cl);
  ok(!fs.existsSync(path.join(pd, 'dataset', '.label.lock')), 'lock released');
  const again = runLabel(pd); ok(again.summary.takes === 0 && again.summary.clips === 0, 'resume does not redo finished takes ' + JSON.stringify(again.summary));
  const rv = await j('/api/review/clips'); ok(rv.body.counts.total === 1 && rv.body.clips[0].approved === true && rv.body.clips[0].text === 'Open the folder.', 'review list');
});
await step('security', async () => {
  const r = await fetch(`${B}/api/take/start`, { method: 'POST', headers: { Origin: 'http://evil.com', 'Content-Type': 'application/json' }, body: '{"tag":"cloud-safe"}' });
  ok(r.status === 403, 'origin ' + r.status);
  ok((await j('/media/..%2f..%2fserver.mjs')).status === 400, 'bad id');
  ok((await j('/..%2fserver.mjs')).status === 403, 'traversal');
  ok((await j('/api/take/t-20200101-000000-001/finish', { method: 'POST' })).status === 404, '404');
});
await step('review endpoints', async () => {
  let r = await j('/api/review/clips'); ok(r.status === 200 && Array.isArray(r.body.clips) && typeof r.body.counts.total === 'number', 'list');
  ok((await j('/api/review/clips?tag=x')).status === 400, 'bad tag');
  ok((await j('/api/review/clips?type=x')).status === 400, 'bad type');
  ok((await j('/api/review/clips?needs_review=1&tag=cloud-safe&type=spoken-natural')).status === 200, 'filters');
  ok((await j('/clip/..%2fserver')).status === 400, 'clip bad id');
  ok((await j('/clip/t-20200101-000000-001-001')).status === 404, 'clip 404');
  ok((await post('/api/review/clip/t-20200101-000000-001-001', { approved: true })).status === 404, 'post 404');
  ok((await post('/api/review/clip/bad', {})).status === 400, 'post bad id');
  const o = await fetch(B + '/api/review/clip/t-20200101-000000-001-001', { method: 'POST', headers: { Origin: 'http://evil.com' }, body: '{}' }); ok(o.status === 403, 'origin');
  const c = r.body.clips[0]; if (!c) return; // round-trip only when real/synthetic clips exist
  const u = '/api/review/clip/' + c.clip_id;
  ok((await post(u, { approved: 'yes' })).status === 400, 'bad approved type');
  r = await post(u, { text: c.text + ' x', approved: !c.approved }); ok(r.status === 200 && r.body.text === (c.text + ' x').trim() && r.body.approved === !c.approved, JSON.stringify(r.body));
  r = await post(u, { text: c.text, approved: !!c.approved }); ok(r.status === 200 && r.body.text === c.text, 'restore');
  const v = await fetch(B + '/clip/' + c.clip_id, { headers: { Range: 'bytes=0-99' } }); ok(v.status === 206 && v.headers.get('content-type') === 'video/mp4', 'clip range ' + v.status);
  await v.arrayBuffer();
});
await step('delete to trash', async () => {
  const r = await j(`/api/take/${id}`, { method: 'DELETE' }); ok(r.status === 200, JSON.stringify(r.body));
  ok((await j('/api/takes')).body.every(x => x.id !== id), 'still listed');
  ok((await fetch(`${B}/media/${id}`).then(r => r.status)) === 404, 'media 404');
  const { existsSync, rmSync } = await import('node:fs');
  const t = path.join(profDir(slug), 'data', '_trash', id);
  ok(existsSync(t + '.webm') && existsSync(t + '.json'), 'in trash');
  // undo: restore from trash, list again, then delete again
  let u = await post(`/api/trash/${id}/restore`, {}); ok(u.status === 200, 'restore ' + JSON.stringify(u.body));
  ok((await j('/api/takes')).body.some(x => x.id === id), 'restored in list');
  ok((await j(`/api/take/${id}`, { method: 'DELETE' })).status === 200, 'delete again');
  ok((await post('/api/trash/t-20200101-000000-001/restore', {})).status === 404, 'restore 404');
  rmSync(t + '.webm'); rmSync(t + '.json'); // clean up test take
});
await step('takes paging and summary', async () => {
  const all = (await j('/api/takes')).body; const r = await fetch(B + '/api/takes?limit=1&offset=0'); const one = await r.json();
  ok(one.length <= 1 && Number(r.headers.get('x-total-count')) === all.length, 'limit/total');
  const sm = await j('/api/takes/summary'); ok(sm.status === 200 && typeof sm.body.count === 'number' && typeof sm.body.minutes.silent === 'number', 'summary');
  const rv = await j('/api/review/clips?limit=2&offset=0'); ok(rv.status === 200 && rv.body.clips.length <= 2, 'review limit');
});
await step('inbox upload, status, list, traversal', async () => {
  const inbox = path.join(profDir(slug), 'inbox'), name = 'zz-test-upload.mp4';
  const up = (n, body) => j('/api/inbox/upload?name=' + encodeURIComponent(n), { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body });
  try {
    let r = await up(name, Buffer.from('not really a video')); ok(r.status === 200 && r.body.name === name && r.body.size === 18, JSON.stringify(r.body));
    ok(fs.existsSync(path.join(inbox, name)), 'file on disk');
    r = await j('/api/inbox/status'); const f = r.body.files.find(x => x.name === name);
    ok(r.status === 200 && f && f.status === 'new' && f.size === 18 && r.body.job && typeof r.body.total === 'number', 'status ' + JSON.stringify(r.body.job));
    r = await j('/api/inbox/status?limit=1'); ok(r.body.files.length <= 1, 'status limit');
    r = await up(name, Buffer.from('second')); ok(r.status === 200 && r.body.name === 'zz-test-upload-2.mp4', 'dedupe ' + JSON.stringify(r.body));
    ok((await up('..%2f..%2fevil.mp4', Buffer.from('x'))).status === 400, 'traversal encoded');
    ok((await up('../evil.mp4', Buffer.from('x'))).status === 400, 'traversal dots');
    ok((await up('a\\b.mp4', Buffer.from('x'))).status === 400, 'backslash');
    ok((await up('..\\..\\evil.mp4', Buffer.from('x'))).status === 400, 'backslash traversal');
    ok((await up('notes.txt', Buffer.from('x'))).status === 400, 'bad ext');
    ok((await up('empty.mp4', Buffer.alloc(0))).status === 400, 'empty');
    ok((await up('', Buffer.from('x'))).status === 400, 'no name');
    ok(!fs.existsSync(path.join(ROOT, 'evil.mp4')) && !fs.existsSync(path.join(inbox, '..', 'evil.mp4')), 'nothing escaped');
    const o = await fetch(B + '/api/inbox/upload?name=x.mp4', { method: 'POST', headers: { Origin: 'http://evil.com' }, body: 'x' }); ok(o.status === 403, 'origin');
    r = await post('/api/inbox/from-take', { id: 'nope' }); ok(r.status === 400 || r.status === 404, 'from-take bad id');
    r = await j('/api/model/status'); ok(r.status === 200 && typeof r.body.ready === 'boolean' && r.body.data && Array.isArray(r.body.log), 'model status');
  } finally {
    for (const n of fs.readdirSync(inbox)) if (n.startsWith('zz-test-upload')) fs.rmSync(path.join(inbox, n), { force: true });
    for (const n of fs.readdirSync(path.join(inbox, 'transcripts'))) if (n.startsWith('zz-test-upload')) fs.rmSync(path.join(inbox, 'transcripts', n), { force: true });
  }
});
await step('profiles are isolated', async () => {
  const before = (await j('/api/takes')).body.length;
  let r = await post('/api/profiles', { name: 'ZZ Test Person', mode: 'spoken', company: 'Acme', role: 'engineer', words: ['Kubernetes', 'Priya'] });
  ok(r.status === 200 && r.body.active.slug === 'zz-test-person' && r.body.active.mode === 'spoken', JSON.stringify(r.body).slice(0, 200));
  const d = profDir('zz-test-person');
  try {
    ok(['data', 'dataset', 'inbox', 'models'].every(x => fs.existsSync(path.join(d, x))) && fs.existsSync(path.join(d, 'hotwords.txt')) && JSON.parse(fs.readFileSync(path.join(d, 'profile.json'), 'utf8')).name === 'ZZ Test Person', 'profile files');
    ok(r.body.personal.length >= 8 && r.body.personal.some(x => x.includes('ZZ Test Person')) && r.body.personal.some(x => x.includes('Kubernetes')), 'personal phrases');
    ok((await j('/api/takes')).body.length === 0, 'new profile has no takes (isolated)');
    ok((await post('/api/profiles', { name: '', mode: 'silent' })).status === 400, 'name required');
    ok((await post('/api/profiles', { name: 'x', mode: 'loud' })).status === 400, 'mode validated');
    ok((await post('/api/profiles/activate', { slug: '../x' })).status === 404, 'bad slug');
    ok((await post('/api/profile/mode', { mode: 'silent' })).body.active.mode === 'silent', 'mode change');
  } finally {
    const back = await post('/api/profiles/activate', { slug }); ok(back.status === 200 && back.body.active.slug === slug, 'switch back');
    fs.rmSync(d, { recursive: true, force: true });
  }
  ok((await j('/api/takes')).body.length === before, 'original profile intact');
});
await step('my words: api, dedupe, cap, bad input, isolation', async () => {
  const hotFile = path.join(profDir(slug), 'hotwords.txt'), hash = () => { try { return fs.readFileSync(hotFile, 'utf8'); } catch { return null; } };
  const origHot = hash(), origWords = (await j('/api/words')).body.words;
  let r = await post('/api/profiles', { name: 'ZZ Words Test', mode: 'silent', company: 'Acme', role: 'engineer', words: ['Kubernetes'] });
  ok(r.status === 200 && r.body.active.slug === 'zz-words-test', 'create ' + JSON.stringify(r.body).slice(0, 120));
  const d = profDir('zz-words-test'), hot = () => fs.readFileSync(path.join(d, 'hotwords.txt'), 'utf8').split('\n').filter(Boolean), phr = () => fs.readFileSync(path.join(d, 'personal-phrases.txt'), 'utf8');
  try {
    r = await j('/api/words'); ok(r.status === 200 && r.body.words.join() === 'Kubernetes' && r.body.phrases_added === 0, 'get ' + JSON.stringify(r.body));
    r = await post('/api/words', { add: ['Pied Piper', 'quokkaware', 'QUOKKAWARE', '  pied piper ', 'Caf\u00e9 \u2603 Zed', 'a#b', '', '   '] });
    ok(r.status === 200 && r.body.added === 4 && r.body.words.length === 5, 'add ' + JSON.stringify(r.body));
    ok(r.body.words.includes('Pied Piper') && r.body.words.includes('quokkaware') && r.body.words.every(w => /^[\x20-\x7E]+$/.test(w) && !w.includes('#')), 'ascii/no hash/dedupe ' + r.body.words);
    ok(r.body.phrases_added === 4, 'phrases_added ' + r.body.phrases_added);
    ok(hot().includes('ZZ Words Test') && hot().includes('Acme') && hot().includes('Pied Piper') && hot().includes('quokkaware') && hot().includes('Kubernetes'), 'hotwords.txt ' + hot());
    ok(fs.readdirSync(d).every(f => !f.endsWith('.tmp')), 'no temp file left');
    ok(phr().split('\n').filter(l => l.includes('Pied Piper')).length === 1 && phr().includes('quokkaware'), 'one phrase per new word');
    const n = phr().split('\n').length;
    r = await post('/api/words', { add: ['pied piper', 'KUBERNETES'] }); ok(r.status === 200 && r.body.added === 0 && r.body.phrases_added === 0 && phr().split('\n').length === n, 're-add is a no-op');
    r = await post('/api/words', { remove: ['kubernetes', 'not there'] }); ok(r.body.removed === 1 && !r.body.words.includes('Kubernetes') && !hot().includes('Kubernetes'), 'remove ' + JSON.stringify(r.body));
    r = await post('/api/words', { add: ['Zeta Word'], make_phrases: false }); ok(r.body.added === 1 && r.body.phrases_added === 0 && !phr().includes('Zeta Word'), 'make_phrases false');
    r = await post('/api/words', { add: ['Kubernetes'] }); ok(r.body.added === 1 && r.body.phrases_added === 0, 're-added word already has a phrase');
    r = await post('/api/words', { add: ['x'.repeat(80)] }); ok(r.body.words.at(-1).length === 60, 'trim to 60');
    r = await post('/api/words', { add: Array.from({ length: 250 }, (_, i) => 'bulk word ' + i), make_phrases: false });
    ok(r.status === 200 && r.body.words.length === 200 && r.body.skipped > 0 && hot().length <= 202, 'cap ' + r.body.words.length + ' skipped ' + r.body.skipped);
    ok((await j('/api/profile')).body.active.words.length === 200, 'meta words');
    for (const bad of [{ add: 'foo' }, { add: [1] }, { remove: {} }, { add: [null] }, { make_phrases: 'yes' }, { add: Array(1001).fill('a') }]) ok((await post('/api/words', bad)).status === 400, 'bad ' + JSON.stringify(bad).slice(0, 40));
    ok((await j('/api/words', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{nope' })).status === 400, 'invalid json');
    ok((await j('/api/words', { method: 'DELETE' })).status === 405, 'method');
    r = await fetch(B + '/api/words', { method: 'POST', headers: { Origin: 'http://evil.com', 'Content-Type': 'application/json' }, body: '{"add":["evil"]}' }); ok(r.status === 403, 'origin ' + r.status);
    ok(!(await j('/api/words')).body.words.includes('evil'), 'evil not added');
  } finally {
    const back = await post('/api/profiles/activate', { slug }); ok(back.status === 200 && back.body.active.slug === slug, 'switch back');
    fs.rmSync(d, { recursive: true, force: true });
  }
  const after = await j('/api/words'); ok(JSON.stringify(after.body.words) === JSON.stringify(origWords) && hash() === origHot, 'original profile words untouched (isolation)');
});
await step('my words: train helpers (reconcile, auto-finish) and decoder', async () => {
  const vm = await import('node:vm'), code = fs.readFileSync(path.join(ROOT, 'public', 'flow.js'), 'utf8'), ctx = { globalThis: null }; ctx.globalThis = ctx; vm.runInNewContext(code, ctx);
  const F = ctx.AXFlow, G = ['g1', 'g2', 'g3'];
  const saved = [{ text: 'a', yours: true }, { text: 'b', yours: true }, ...G.map(t => ({ text: t, yours: false }))];
  let x = F.reconcile(saved, 3, G, ['a', 'b', 'n1', 'n2']);
  ok(x.entries.length === 7 && x.pos === 3 && x.entries[x.pos].text === 'g2' && x.entries[4].text === 'n1' && x.entries[5].text === 'n2' && x.entries[4].yours, 'new phrases go to the next positions, position kept');
  x = F.reconcile(saved, 3, G, ['a', 'b']); ok(x.entries.length === 5 && x.pos === 3 && !x.inserted, 'unchanged');
  x = F.reconcile(saved, 3, G, ['b']); ok(x.entries.length === 4 && x.entries[x.pos].text === 'g2', 'removed phrase drops, position follows the phrase');
  const t = (diffs) => { const f = F.autoFinish(); return diffs.findIndex((dv, i) => f.step(i * 0.2, dv)); };
  ok(t(Array(40).fill(0.3)) === -1, 'never fires before motion');
  ok(t([0.3, 0.3, ...Array(3).fill(6), ...Array(30).fill(0.3)]) === 10, 'fires after ~1.2 s of stillness');
  ok(t([0.3, 6, ...Array(30).fill(0.3)]) === -1, 'a single blip (<0.4 s of motion) does not arm it');
  const py = path.join(ROOT, 'ml', '.venv', 'Scripts', 'python.exe');
  if (fs.existsSync(py)) { const cp = await import('node:child_process'); const o = cp.spawnSync(py, ['test_lm.py'], { cwd: path.join(ROOT, 'ml'), encoding: 'utf8' }); ok(o.status === 0 && /pass/.test(o.stdout), 'python lm tests: ' + (o.stderr || o.stdout)); }
});
/* ---------------- health, failure injection (all on throwaway servers/folders) ---------------- */
const byId = (h, id) => h.checks.find(c => c.id === id);
const rawGet = (port, p, host) => new Promise((res) => { const r = http.request({ host: '127.0.0.1', port, path: p, headers: { Host: host } }, (x) => { let t = ''; x.on('data', c => { t += c; }); x.on('end', () => res({ status: x.statusCode, ct: x.headers['content-type'] || '', t })); }); r.on('error', e => res({ status: 0, t: e.message })); r.end(); });
const writeTake = (dir, slug2, id2, meta, bytes, ageMs = 0) => {
  const d = path.join(dir, 'profiles', slug2, 'data', 'local-only', '2026-12-03'); fs.mkdirSync(d, { recursive: true });
  if (meta !== null) fs.writeFileSync(path.join(d, id2 + '.json'), typeof meta === 'string' ? meta : JSON.stringify({ id: id2, tag: 'local-only', type: 'silent-scripted', prompt_text: 'Open the folder.', status: 'done', duration_s: 2, ...meta }));
  if (bytes !== null) fs.writeFileSync(path.join(d, id2 + '.webm'), bytes);
  if (ageMs) for (const f of [id2 + '.json', id2 + '.webm']) { const p = path.join(d, f); if (fs.existsSync(p)) { const t = new Date(Date.now() - ageMs); fs.utimesSync(p, t, t); } }
};
const treeHash = (d) => { const o = []; const w = (x) => { for (const e of fs.readdirSync(x, { withFileTypes: true })) { const p = path.join(x, e.name); if (e.isDirectory()) w(p); else o.push(e.name + ':' + fs.statSync(p).size); } }; w(d); return o.sort().join('|'); };

await step('health: shape, cache, full refresh, doctor merge', async () => {
  let r = await j('/api/health'); ok(r.status === 200 && Array.isArray(r.body.checks) && ['ok', 'warn', 'fail'].includes(r.body.state) && typeof r.body.elapsed === 'number', 'shape ' + JSON.stringify(r.body).slice(0, 200));
  ok(r.body.checks.every(c => c.id && c.title && ['ok', 'warn', 'fail'].includes(c.status) && ['Program', 'Engine', 'Your recordings'].includes(c.group) && typeof c.detail === 'string' && typeof c.fix === 'string'), 'check fields');
  ok(byId(r.body, 'prog.ffmpeg') && byId(r.body, 'prog.files') && byId(r.body, 'data.pairs'), 'core checks present');
  const r2 = await j('/api/health'); ok(r2.body.cached === true && r2.body.generated === r.body.generated, 'cached within 30 s');
  const r3 = await j('/api/health?full=1'); ok(!r3.body.cached && r3.body.deep === true && r3.body.generated !== r.body.generated, 'full=1 forces a fresh run');
  ok(r.body.checks.some(c => c.id.startsWith('doctor.')), 'engine self-check merged (doctor.*)');
  ok((await j('/api/health', { method: 'POST' })).status === 405, 'POST not allowed');
});
await step('health: failure injection - corrupt, empty, stuck, orphan, bad manifest line (read-only, server survives)', async () => {
  ok(haveSyn, 'need synthetic video');
  const S = await spawnServer(); const s2 = 'inject';
  ok((await S.post('/api/profiles', { name: 'Inject', mode: 'silent' })).status === 200, 'profile');
  const good = fs.readFileSync(SYN), rnd = Buffer.from(Array.from({ length: 4000 }, (_, i) => (i * 7919) % 251));
  writeTake(S.dir, s2, 't-20261203-100000-001', {}, good);
  writeTake(S.dir, s2, 't-20261203-100001-001', {}, rnd);                         // corrupt webm
  writeTake(S.dir, s2, 't-20261203-100002-001', {}, Buffer.alloc(0));              // zero-byte
  writeTake(S.dir, s2, 't-20261203-100003-001', { status: 'recording' }, good.subarray(0, 100), 3600e3); // crash leftover
  writeTake(S.dir, s2, 't-20261203-100004-001', null, good);                       // video without details
  writeTake(S.dir, s2, 't-20261203-100005-001', '{broken json', good);             // unreadable details
  const dsd = path.join(S.dir, 'profiles', s2, 'dataset', 'local-only'); fs.mkdirSync(path.join(dsd, 'clips'), { recursive: true });
  fs.writeFileSync(path.join(dsd, 'manifest.jsonl'), JSON.stringify({ clip_id: 't-20261203-100000-001-001', clip: 'clips/x.mp4', take_id: 't-20261203-100099-001', text: 'ok', duration: 2 }) + '\nthis is not json\n');
  fs.writeFileSync(path.join(dsd, 'clips', 't-20261203-100009-001-001.mp4'), 'stray');
  const before = treeHash(path.join(S.dir, 'profiles', s2));
  const r = await S.j('/api/health?full=1'); ok(r.status === 200, 'health 200');
  const h = r.body, st = (id) => (byId(h, id) || {}).status;
  ok(h.state === 'fail' && h.ok === false, 'overall fail ' + h.state);
  ok(st('data.size') === 'fail' && /t-20261203-100002-001/.test(byId(h, 'data.size').detail), 'zero-byte detected');
  ok(st('data.stuck') === 'warn' && /t-20261203-100003-001/.test(byId(h, 'data.stuck').detail) && /Nothing is deleted/.test(byId(h, 'data.stuck').fix), 'stuck recording warned with a safe hint');
  ok(st('data.pairs') === 'fail' && /100004/.test(byId(h, 'data.pairs').detail), 'orphan video detected');
  ok(st('data.json') === 'fail' && /100005/.test(byId(h, 'data.json').detail), 'unreadable details detected');
  ok(st('data.media') === 'fail' && /100001/.test(byId(h, 'data.media').detail) && !/100000/.test(byId(h, 'data.media').detail), 'corrupt webm flagged, good one not');
  ok(st('data.manifest.parse') === 'fail' && /line 2/.test(byId(h, 'data.manifest.parse').detail), 'bad manifest line flagged with its number');
  ok(st('data.manifest.clips') === 'fail' && st('data.manifest.orphans') === 'warn', 'missing clip + stray clip');
  ok(h.checks.filter(c => c.status !== 'ok').every(c => c.fix.length > 10), 'every problem has a fix hint');
  ok(treeHash(path.join(S.dir, 'profiles', s2)) === before, 'health check changed nothing on disk');
  ok((await S.j('/api/takes')).status === 200 && (await S.j('/api/review/clips')).status === 200, 'normal endpoints still work with bad data');
  // selfcheck sees the same problems (read-only CLI, throwaway profile)
  const sc = spawnSync(NODE, [path.join(ROOT, 'tools', 'selfcheck.mjs'), '--json', '--no-integration', '--profile', s2], { env: { ...process.env, LIP_DATA_DIR: S.dir }, encoding: 'utf8', windowsHide: true, timeout: 120000 });
  let sj = null; try { sj = JSON.parse(sc.stdout); } catch {}
  ok(sc.status === 1 && sj && sj.checks.some(c => c.id === 'data.size' && c.status === 'fail'), 'selfcheck CLI fails on the same data, exit ' + sc.status);
  // label isolates the bad takes too
  const lr = runLabel(path.join(S.dir, 'profiles', s2));
  ok(lr.summary && lr.summary.takes === 1 && lr.summary.failed >= 3 && lr.code === 1, 'label: 1 good, bad ones logged, exit 1: ' + JSON.stringify(lr.summary));
  ok(fs.readFileSync(path.join(dsd, 'manifest.jsonl'), 'utf8').includes('this is not json'), 'label kept the damaged manifest line untouched');
  await S.stop();
});
await step('health: missing ffmpeg is a blocking failure and Build refuses with JSON', async () => {
  const S = await spawnServer({ FFMPEG: path.join(os.tmpdir(), 'definitely-missing', 'ffmpeg.exe') });
  await S.post('/api/profiles', { name: 'NoFF', mode: 'silent' });
  const r = await S.j('/api/health'); const c = byId(r.body, 'prog.ffmpeg');
  ok(c && c.status === 'fail' && c.blocking === true && /ffmpeg/i.test(c.fix) && r.body.blocking.some(b => b.id === 'prog.ffmpeg'), JSON.stringify(c));
  const t = await S.post('/api/model/train', {}); ok(t.status === 200 && t.body.started === false && /ffmpeg|tools/i.test(t.body.message), 'train refused: ' + JSON.stringify(t.body));
  const lr = runLabel(path.join(S.dir, 'profiles', 'noff'), { FFMPEG: path.join(os.tmpdir(), 'definitely-missing', 'ffmpeg.exe') }); ok(lr.code === 2 && /Missing ffmpeg/.test(lr.err), 'label exits 2 with a clear message: ' + lr.err.slice(0, 100));
  await S.stop();
});
await step('health: missing, garbage and good doctor script', async () => {
  const py = path.join(ROOT, 'ml', '.venv', 'Scripts', 'python.exe'); if (!fs.existsSync(py)) return console.log('  (skipped: no engine installed)');
  const dd = fs.mkdtempSync(path.join(os.tmpdir(), 'lip doctor ')); cleanups.push(async () => rmTree(dd));
  const garbage = path.join(dd, 'garbage.py'), good = path.join(dd, 'good.py'), crash = path.join(dd, 'crash.py');
  fs.writeFileSync(garbage, 'print("not json at all")\n'); fs.writeFileSync(crash, 'import sys\nsys.stderr.write("boom")\nsys.exit(3)\n');
  fs.writeFileSync(good, 'import json,sys\nprint(json.dumps({"ok":False,"checks":[{"id":"gpu","title":"GPU","status":"fail","detail":"No GPU","fix":"Install a driver"},{"id":"model","title":"Model","status":"ok","detail":"","fix":""}],"elapsed":0.1}))\n');
  for (const [script, want, label] of [[path.join(dd, 'nope.py'), 'doctor.missing', 'missing'], [garbage, 'doctor.error', 'garbage'], [crash, 'doctor.error', 'crash']]) {
    const S = await spawnServer({ LIP_DOCTOR_SCRIPT: script }); await S.post('/api/profiles', { name: 'Doc', mode: 'silent' });
    const r = await S.j('/api/health'); ok(r.status === 200 && byId(r.body, want) && byId(r.body, want).status === 'warn', label + ': ' + JSON.stringify(r.body.checks.filter(c => c.id.startsWith('doctor'))));
    ok(r.body.checks.some(c => c.id === 'prog.ffmpeg'), label + ': other checks still run'); await S.stop();
  }
  const S = await spawnServer({ LIP_DOCTOR_SCRIPT: good }); await S.post('/api/profiles', { name: 'Doc', mode: 'silent' });
  const r = await S.j('/api/health'); ok(byId(r.body, 'doctor.gpu').status === 'fail' && byId(r.body, 'doctor.gpu').group === 'Engine' && byId(r.body, 'doctor.model').status === 'ok' && r.body.state === 'fail', 'good doctor merged');
  await S.stop();
});
await step('jobs end cleanly when the child cannot start or crashes (never stuck running)', async () => {
  const poll = async (S, p, done) => { for (let i = 0; i < 80; i++) { const r = await S.j(p); if (done(r.body)) return r.body; await sleep(250); } throw new Error('job still running after 20 s'); };
  // node.exe as the "engine": starts, fails to parse the .py script, exits non-zero with stderr text
  let S = await spawnServer({ LIP_ENGINE_PY: NODE }); await S.post('/api/profiles', { name: 'Jobs', mode: 'silent' });
  let r = await S.post('/api/inbox/transcribe', {}); ok(r.status === 200 && r.body.started === true, 'transcribe starts ' + JSON.stringify(r.body));
  let b = await poll(S, '/api/inbox/status', x => !x.job.running); ok(/exit|stopped/i.test(b.job.error) && b.job.error.length > 20, 'transcribe error is explained: ' + b.job.error);
  r = await S.post('/api/model/train', {}); ok(r.status === 200 && r.body.started === true, 'train starts ' + JSON.stringify(r.body));
  b = await poll(S, '/api/model/status', x => !x.running); ok(/exit/i.test(b.error) && !b.done, 'build error is explained: ' + b.error);
  ok((await S.post('/api/model/train', {})).status === 200, 'can start again after a failed job (not stuck)');
  await S.stop();
  // a file that is not a program: spawn error becomes a plain sentence
  const fake = path.join(os.tmpdir(), 'lip-not-a-program-' + process.pid + '.exe'); fs.writeFileSync(fake, 'text, not an exe'); cleanups.push(async () => fs.rmSync(fake, { force: true }));
  S = await spawnServer({ LIP_ENGINE_PY: fake }); await S.post('/api/profiles', { name: 'Jobs', mode: 'silent' });
  r = await S.post('/api/inbox/transcribe', {}); ok(r.status === 200, 'transcribe request answered');
  b = await poll(S, '/api/inbox/status', x => !x.job.running); ok(/Could not start|stopped/i.test(b.job.error), 'spawn failure explained: ' + b.job.error);
  r = await S.post('/api/model/train', {}); b = await poll(S, '/api/model/status', x => !x.running); ok(/Could not start|stopped/i.test(b.error) || (r.body.started === false && /Could not start/.test(r.body.message)), 'build spawn failure explained: ' + b.error + JSON.stringify(r.body));
  await S.stop();
});
await step('protections: Host header, Origin, errors are JSON', async () => {
  const port = Number(new URL(B).port);
  const bad = await rawGet(port, '/api/takes', 'evil.example.com'); ok(bad.status === 403 && /json/.test(bad.ct) && JSON.parse(bad.t).error, 'wrong Host rejected with JSON: ' + bad.status);
  const rb = await rawGet(port, '/api/takes', 'localhost:' + port); ok(rb.status === 200, 'localhost Host accepted');
  for (const p of ['/api/nope', '/missing.html', '/media/bad-id', '/api/review/clip/zzz']) { const r = await rawGet(port, p, '127.0.0.1:' + port); ok(/json/.test(r.ct) && typeof JSON.parse(r.t).error === 'string', p + ' -> ' + r.status + ' ' + r.ct); }
  const o = await fetch(B + '/api/health', { method: 'POST', headers: { Origin: 'http://evil.com' } }); ok(o.status === 403, 'foreign Origin on POST'); await o.arrayBuffer();
});
await step('label: lock file blocks a second run; stale lock is recovered', async () => {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'lip lock ')); cleanups.push(async () => rmTree(d));
  fs.mkdirSync(path.join(d, 'dataset'), { recursive: true });
  fs.writeFileSync(path.join(d, 'dataset', '.label.lock'), JSON.stringify({ pid: process.pid, started: Date.now() }));
  let r = runLabel(d); ok(r.code === 3 && /in progress/.test(r.err), 'live lock -> exit 3: ' + r.code + r.err.slice(0, 80));
  fs.writeFileSync(path.join(d, 'dataset', '.label.lock'), JSON.stringify({ pid: 999999, started: Date.now() }));
  r = runLabel(d); ok(r.code === 0 && !fs.existsSync(path.join(d, 'dataset', '.label.lock')), 'stale lock removed, run ok, lock released: ' + r.code);
});

for (const c of cleanups.reverse()) { try { await c(); } catch {} }
console.log(fails ? `${fails} step(s) FAILED` : 'ALL PASS');
process.exit(fails ? 1 : 0);
