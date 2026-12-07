#!/usr/bin/env node
// Lip Recorder self-check: compile/syntax, tooling, checksums, data integrity, integration.
//   node tools/selfcheck.mjs [--json] [--quick] [--fix-hints] [--update-checksums] [--profile <slug>] [--no-integration]
// Read-only against real data. The integration step runs a throwaway server on a free port with its own temp data folder.
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import http from 'node:http';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as PF from '../paths.mjs';
import * as H from '../health.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2), has = (f) => args.includes(f), optv = (f) => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : null; };
const JSON_OUT = has('--json'), QUICK = has('--quick'), HINTS = has('--fix-hints'), UPDATE = has('--update-checksums');
const FFMPEG = PF.ffmpegPath(ROOT);
const PY = process.env.LIP_ENGINE_PY || path.join(ROOT, 'ml', '.venv', 'Scripts', 'python.exe');
const CHECKSUMS = path.join(ROOT, 'tools', 'checksums.json');
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
const t0 = Date.now(), out = [];
const add = (section, id, title, status, detail = '', fix = '', group = 'Program') => out.push({ ...H.mk(id, group, title, status, detail, fix), section });
const list = (a, n = 5) => a.slice(0, n).join('; ') + (a.length > n ? ` (+${a.length - n} more)` : '');
const sha256 = (f) => new Promise((res, rej) => { const h = crypto.createHash('sha256'); fs.createReadStream(f).on('data', d => h.update(d)).on('error', rej).on('end', () => res(h.digest('hex'))); });

/* ---------- 1. compile / syntax ---------- */
function walk(dir, exts, skip, acc = []) {
  let ents = []; try { ents = fs.readdirSync(dir, { withFileTypes: true }); } catch { return acc; }
  for (const e of ents) {
    const p = path.join(dir, e.name), rel = path.relative(ROOT, p).replace(/\\/g, '/');
    if (e.isDirectory()) { if (!skip.some(s => rel === s || rel.startsWith(s + '/') || e.name === 'node_modules' || e.name === '__pycache__' || e.name === '.git')) walk(p, exts, skip, acc); }
    else if (exts.includes(path.extname(e.name))) acc.push(p);
  }
  return acc;
}
async function compileChecks() {
  const skip = ['dist', 'ml/.venv', 'profiles', 'data', 'backups', 'build', 'inbox', 'live/captures', 'ml/cache', 'ml/models', 'live/.venv'];
  const js = walk(ROOT, ['.mjs', '.js', '.cjs'], skip), bad = [];
  let i = 0;
  await Promise.all(Array.from({ length: 4 }, async () => {
    while (i < js.length) {
      const f = js[i++], r = await H.sh(process.execPath, ['--check', f], { timeout: 30000 });
      if (r.code !== 0) bad.push(`${path.relative(ROOT, f)}: ${H.tail(r.stderr, 140)}`);
    }
  }));
  add('Compile', 'compile.js', 'JavaScript syntax (node --check)', bad.length ? 'fail' : 'ok', bad.length ? list(bad) : `${js.length} files parse.`, bad.length ? 'Open the named file at the reported line and fix the syntax error before running the app.' : '');

  const htmls = walk(path.join(ROOT, 'public'), ['.html'], []), hb = []; let scripts = 0;
  for (const f of htmls) {
    const t = fs.readFileSync(f, 'utf8'), re = /<script([^>]*)>([\s\S]*?)<\/script>/gi; let m, n = 0;
    while ((m = re.exec(t))) {
      if (/\bsrc\s*=/.test(m[1]) || /type\s*=\s*["']?(application\/(ld\+)?json|importmap|text\/template)/i.test(m[1])) continue;
      if (!m[2].trim()) continue; scripts++; n++;
      try { new vm.Script(m[2], { filename: path.basename(f) + '#script' + n }); } catch (e) { hb.push(`${path.basename(f)} script ${n}: ${e.message}`); }
    }
  }
  add('Compile', 'compile.html', 'Page scripts (inline <script>)', hb.length ? 'fail' : 'ok', hb.length ? list(hb) : `${scripts} inline scripts in ${htmls.length} pages parse.`, hb.length ? 'Fix the syntax error in that page; the page would show blank or broken buttons.' : '');

  // JSON validity
  const jb = []; let jn = 0;
  const jsonFiles = [path.join(ROOT, 'package.json'), CHECKSUMS];
  const slug = optv('--profile') || PF.activeSlug();
  if (slug) { try { jsonFiles.push(PF.resolveProfile(slug).meta); } catch {} }
  for (const f of jsonFiles) { if (!fs.existsSync(f)) continue; jn++; try { JSON.parse(fs.readFileSync(f, 'utf8').replace(/^\uFEFF/, '')); } catch (e) { jb.push(`${path.relative(ROOT, f)}: ${e.message}`); } }
  if (slug) for (const tag of H.TAGS) {
    const mf = path.join(PF.resolveProfile(slug).dataset, tag, 'manifest.jsonl'); if (!fs.existsSync(mf)) continue; jn++;
    let n = 0; for (const l of fs.readFileSync(mf, 'utf8').split(/\r?\n/)) { n++; if (!l.trim()) continue; try { JSON.parse(l); } catch { jb.push(`${tag}/manifest.jsonl line ${n}`); } }
  }
  add('Compile', 'compile.json', 'JSON files valid', jb.length ? 'fail' : 'ok', jb.length ? list(jb) : `${jn} JSON files parse.`, jb.length ? 'Open the file and fix the damaged line. Restore from backups\\ if needed.' : '');

  // Python syntax: parse only (py_compile would write .pyc files into the program folder)
  if (!fs.existsSync(PY)) add('Compile', 'compile.py', 'Python syntax', 'warn', 'Python engine not installed, so .py files were not checked.', 'Install the engine (ml/README.md) to check these.');
  else {
    const files = [...walk(path.join(ROOT, 'ml'), ['.py'], ['ml/.venv', 'ml/cache', 'ml/models']).filter(f => path.dirname(f) === path.join(ROOT, 'ml')), ...walk(path.join(ROOT, 'live'), ['.py'], ['live/.venv', 'live/captures', 'live/logs']).filter(f => path.dirname(f) === path.join(ROOT, 'live'))];
    const code = 'import sys\nbad=[]\nfor f in sys.argv[1:]:\n    try:\n        compile(open(f,encoding="utf-8-sig").read(), f, "exec")\n    except SyntaxError as e:\n        bad.append(f+":"+str(e.lineno)+": "+str(e.msg))\nprint("\\n".join(bad))\nsys.exit(1 if bad else 0)\n';
    const r = await H.sh(PY, ['-I', '-c', code, ...files], { timeout: 60000 });
    add('Compile', 'compile.py', 'Python syntax (ml, live)', r.error ? 'warn' : r.code === 0 ? 'ok' : 'fail', r.error ? H.spawnProblem(r.error, 'Python') : r.code === 0 ? `${files.length} files compile.` : H.tail(r.stdout || r.stderr, 400), r.code === 0 ? '' : 'Fix the reported line, or reinstall the engine files.');
  }
}

/* ---------- 2. dependencies / tooling ---------- */
async function toolingChecks() {
  const prog = await H.programChecks({ root: ROOT, ffmpeg: FFMPEG, py: PY, dataDir: ROOT });
  for (const c of prog) out.push({ ...c, section: 'Tooling' });
  const el = path.join(ROOT, 'node_modules', 'electron', 'dist', 'electron.exe');
  add('Tooling', 'tool.electron', 'Electron program', fs.existsSync(el) && fs.statSync(el).size > 1e6 ? 'ok' : 'warn', fs.existsSync(el) ? 'electron.exe present.' : 'node_modules\\electron\\dist\\electron.exe not found.', 'Run "npm install" in the project folder (only needed to start the desktop shell or build the installer).');
  const venv = path.join(ROOT, 'ml', '.venv');
  add('Tooling', 'tool.venv', 'Python environment', fs.existsSync(path.join(venv, 'pyvenv.cfg')) ? 'ok' : 'warn', fs.existsSync(venv) ? 'ml\\.venv present.' : 'ml\\.venv is missing.', 'See ml/README.md to create it. Recording works without it.');

  // Path-with-spaces + Unicode: real subprocess spawns of ffmpeg and python
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lip check ')), dir = path.join(tmp, 'folder with spaces \u00e9'), res = [];
  try {
    fs.mkdirSync(dir);
    if (fs.existsSync(FFMPEG)) {
      const f = path.join(dir, 'spaced name.mp4'), r = await H.sh(FFMPEG, ['-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=10', '-t', '0.5', '-c:v', 'libx264', f], { timeout: 30000 });
      const ok = r.code === 0 && fs.existsSync(f) && fs.statSync(f).size > 0; res.push(ok ? 'ffmpeg ok' : 'ffmpeg failed: ' + (r.error ? H.spawnProblem(r.error, 'ffmpeg') : H.tail(r.stderr, 120)));
    } else res.push('ffmpeg missing');
    if (fs.existsSync(PY)) {
      const s = path.join(dir, 'spaced script.py'); fs.writeFileSync(s, 'import sys,os\nopen(sys.argv[1],"w").write("ok")\n');
      const o = path.join(dir, 'spaced out.txt'), r = await H.sh(PY, ['-I', s, o], { timeout: 30000 });
      res.push(r.code === 0 && fs.existsSync(o) ? 'python ok' : 'python failed: ' + (r.error ? H.spawnProblem(r.error, 'Python') : H.tail(r.stderr, 120)));
    } else res.push('python missing');
  } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
  const badp = res.filter(x => /failed/.test(x));
  add('Tooling', 'tool.spaces', 'Paths with spaces and accents', badp.length ? 'fail' : res.some(x => /missing/.test(x)) ? 'warn' : 'ok', res.join(', ') + `. (The project path itself ${ROOT.includes(' ') ? 'contains spaces' : 'has no spaces'}.)`, badp.length ? 'A tool refuses paths with spaces. Move the app to a folder without special characters, or reinstall the tool.' : '');
}

/* ---------- 3. checksums ---------- */
function installerFiles() {
  const dist = path.join(ROOT, 'dist'), exe = path.join(dist, `Lip Recorder Setup ${pkg.version}.exe`);
  return { exe, map: exe + '.blockmap', dist };
}
async function checksumChecks() {
  const ff = path.join(ROOT, 'resources', 'bin', 'ffmpeg.exe'), { exe, map } = installerFiles();
  const tracked = [[ff, 'resources/bin/ffmpeg.exe', 1e6]]; if (fs.existsSync(exe)) tracked.push([exe, 'dist/' + path.basename(exe), 1e6]);
  let known = {}; try { known = JSON.parse(fs.readFileSync(CHECKSUMS, 'utf8')).files || {}; } catch {}
  if (UPDATE) {
    const files = {}; for (const [f, key] of tracked) { if (!fs.existsSync(f)) continue; files[key] = { sha256: await sha256(f), size: fs.statSync(f).size }; }
    fs.writeFileSync(CHECKSUMS, JSON.stringify({ note: 'Trust on first use. Refresh with: node tools/selfcheck.mjs --update-checksums', updated: new Date().toISOString(), files }, null, 2) + '\n');
    known = files; add('Checksums', 'sum.updated', 'Checksum list refreshed', 'ok', `Recorded ${Object.keys(files).length} file(s) in tools/checksums.json.`);
  }
  for (const [f, key, minSize] of tracked) {
    const name = path.basename(f);
    let st; try { st = fs.statSync(f); } catch { add('Checksums', 'sum.' + key, name, 'fail', 'File is missing.', 'Reinstall or rebuild.'); continue; }
    if (st.size === 0) { add('Checksums', 'sum.' + key, name, 'fail', 'File is empty (0 bytes).', 'Re-download or rebuild it.'); continue; }
    if (st.size < minSize) { add('Checksums', 'sum.' + key, name, 'fail', `Only ${st.size} bytes: the file looks truncated.`, 'Re-download or rebuild it.'); continue; }
    const head = Buffer.alloc(2); const fd = fs.openSync(f, 'r'); fs.readSync(fd, head, 0, 2, 0); fs.closeSync(fd);
    if (head.toString('latin1') !== 'MZ') { add('Checksums', 'sum.' + key, name, 'fail', 'Not a valid Windows program (bad header).', 'The file is corrupt. Re-download or rebuild it.'); continue; }
    if (QUICK && st.size > 50e6 && !UPDATE) { add('Checksums', 'sum.' + key, name, 'ok', `${(st.size / 1e6).toFixed(0)} MB, header valid (hash skipped in --quick).`); continue; }
    const h = await sha256(f), k = known[key];
    if (!k) add('Checksums', 'sum.' + key, name, 'warn', `No recorded checksum yet. Current SHA-256: ${h.slice(0, 16)}...`, 'Run: node tools/selfcheck.mjs --update-checksums (trusts the current file).');
    else if (k.sha256 !== h) add('Checksums', 'sum.' + key, name, 'fail', `SHA-256 differs from the recorded value (${h.slice(0, 12)}... vs ${k.sha256.slice(0, 12)}...).`, 'The file changed or is corrupt. If you replaced it on purpose, run: node tools/selfcheck.mjs --update-checksums. Otherwise restore it.');
    else add('Checksums', 'sum.' + key, name, 'ok', `SHA-256 matches (${h.slice(0, 12)}...), ${(st.size / 1e6).toFixed(1)} MB.`);
  }
  // installer <-> blockmap pairing
  if (fs.existsSync(exe)) {
    if (!fs.existsSync(map)) add('Checksums', 'sum.blockmap', 'Installer blockmap', 'fail', 'The installer has no .blockmap next to it.', 'Auto-updates need the pair. Run "npm run dist" again.');
    else {
      try {
        const bm = JSON.parse(zlib.gunzipSync(fs.readFileSync(map)).toString('utf8')), total = (bm.files || []).reduce((a, f) => a + (f.sizes || []).reduce((x, y) => x + y, 0), 0), sz = fs.statSync(exe).size;
        add('Checksums', 'sum.blockmap', 'Installer blockmap', total === sz ? 'ok' : 'fail', total === sz ? 'Blockmap describes this exact installer.' : `Blockmap covers ${total} bytes but the installer is ${sz}.`, total === sz ? '' : 'They are from different builds or one is truncated. Run "npm run dist" again.');
      } catch (e) { add('Checksums', 'sum.blockmap', 'Installer blockmap', 'fail', 'Blockmap is unreadable: ' + e.message, 'Run "npm run dist" again.'); }
    }
  } else add('Checksums', 'sum.installer', 'Installer', 'ok', `No installer for v${pkg.version} in dist\\ (nothing to check).`);
  const packed = path.join(installerFiles().dist, 'win-unpacked', 'resources', 'bin', 'ffmpeg.exe');
  if (fs.existsSync(packed) && fs.existsSync(ff) && !QUICK) { const [a, b] = await Promise.all([sha256(packed), sha256(ff)]); add('Checksums', 'sum.packed', 'Packaged ffmpeg matches source', a === b ? 'ok' : 'warn', a === b ? 'dist copy is identical.' : 'The ffmpeg inside dist\\win-unpacked differs from resources\\bin.', a === b ? '' : 'Rebuild the installer with "npm run dist".'); }
}

/* ---------- 4. data (read-only) ---------- */
async function dataSection() {
  const slug = optv('--profile') || PF.activeSlug();
  if (!slug) { add('Data', 'data.none', 'Recordings', 'ok', 'No profile yet (first run), nothing to check.', '', 'Your recordings'); return; }
  const p = PF.resolveProfile(slug);
  const cs = [await H.metaCheck(p), ...await H.dataChecks(p, { ffmpeg: FFMPEG, deep: !QUICK })];
  for (const c of cs) out.push({ ...c, section: 'Data' });
}

/* ---------- 5. integration (throwaway server) ---------- */
const req = (port, method, p, { body, headers = {}, host } = {}) => new Promise((resolve) => {
  const r = http.request({ host: '127.0.0.1', port, method, path: p, headers: { Host: host || `127.0.0.1:${port}`, ...headers } }, (res) => {
    const parts = []; res.on('data', c => parts.push(c)); res.on('end', () => { const buf = Buffer.concat(parts), text = buf.toString('utf8'); let json = null; try { json = JSON.parse(text); } catch {} resolve({ status: res.statusCode, headers: res.headers, text, json, bytes: buf.length }); });
  });
  r.on('error', e => resolve({ status: 0, error: e.message })); r.setTimeout(60000, () => r.destroy(new Error('timeout')));
  if (body) r.write(body); r.end();
});
async function integrationChecks() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lip selfcheck ')), step = (id, title, ok, detail, fix) => add('Integration', 'int.' + id, title, ok ? 'ok' : 'fail', detail, ok ? '' : fix || 'Run "node test-server.mjs" for details.');
  let child = null;
  try {
    child = spawn(process.execPath, [path.join(ROOT, 'server.mjs')], { cwd: ROOT, windowsHide: true, env: { ...process.env, LIP_DATA_DIR: tmp, LIP_PORT: '0', FFMPEG, LIP_DOCTOR_SCRIPT: '' } });
    let log = ''; child.stdout.on('data', d => { log += d; }); child.stderr.on('data', d => { log += d; });
    const port = await new Promise((res) => { const t = setTimeout(() => res(0), 20000); const iv = setInterval(() => { const m = /Recorder on http:\/\/127\.0\.0\.1:(\d+)/.exec(log); if (m) { clearInterval(iv); clearTimeout(t); res(+m[1]); } }, 100); child.on('exit', () => { clearInterval(iv); clearTimeout(t); res(0); }); });
    if (!port) { step('start', 'Server starts', false, 'The server did not start: ' + H.tail(log, 300), 'Run "node server.mjs" in a terminal to see the error.'); return; }
    step('start', 'Server starts', true, `Throwaway server on port ${port} with a temporary data folder.`);
    const J = (m, p, o) => req(port, m, p, o), post = (p, o) => J('POST', p, { body: JSON.stringify(o), headers: { 'Content-Type': 'application/json' } });
    let r = await post('/api/profiles', { name: 'Self Check', mode: 'silent' });
    const slug = r.json && r.json.active && r.json.active.slug; step('profile', 'Create a profile', r.status === 200 && !!slug, `HTTP ${r.status}`);
    if (!slug) return;
    const pdir = path.join(tmp, 'profiles', slug), webm = path.join(tmp, 'synthetic.webm');
    const mk = await H.sh(FFMPEG, ['-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=320x240:rate=30', '-t', '2', '-c:v', 'libvpx', '-b:v', '200k', webm], { timeout: 60000 });
    if (!fs.existsSync(webm)) { step('synthetic', 'Make a synthetic recording', false, 'ffmpeg could not make a test video: ' + (mk.error ? H.spawnProblem(mk.error, 'ffmpeg') : H.tail(mk.stderr, 200)), 'Fix ffmpeg first (see the Tooling section).'); return; }
    const data = fs.readFileSync(webm);
    r = await post('/api/take/start', { tag: 'local-only', type: 'silent-scripted', prompt_text: 'Open the folder.' }); const id = r.json && r.json.id;
    step('record', 'Record: start a take', r.status === 200 && !!id, `HTTP ${r.status}`);
    if (!id) return;
    const half = data.length >> 1;
    for (const part of [data.subarray(0, half), data.subarray(half)]) r = await J('POST', `/api/take/${id}/chunk`, { body: part, headers: { 'Content-Type': 'application/octet-stream' } });
    step('chunks', 'Record: upload chunks', r.status === 200 && r.json && r.json.bytes === data.length, `server holds ${r.json && r.json.bytes} of ${data.length} bytes`);
    r = await post(`/api/take/${id}/finish`, { duration_s: 2 }); step('finish', 'Record: finish', r.status === 200 && r.json.status === 'done' && r.json.size_bytes === data.length, `HTTP ${r.status}`);
    r = await J('GET', '/api/takes'); step('list', 'List takes', r.status === 200 && Array.isArray(r.json) && r.json.some(t => t.id === id), `HTTP ${r.status}`);
    r = await J('GET', `/media/${id}`, { headers: { Range: 'bytes=0-9' } }); step('media', 'Play a take (range request)', r.status === 206 && r.bytes === 10, `HTTP ${r.status}`);
    // label with the real script, pointed at the throwaway profile
    const lab = await H.sh(process.execPath, [path.join(ROOT, 'label.mjs'), '--json'], { timeout: 180000, cwd: ROOT, env: { ...process.env, LIP_PROFILE_DIR: pdir, FFMPEG } });
    let sum = null; try { sum = JSON.parse(lab.stdout.trim().split(/\r?\n/).pop()).summary; } catch {}
    step('label', 'Label: cut clips (label.mjs)', lab.code === 0 && sum && sum.takes === 1 && sum.clips === 1 && sum.failed === 0, lab.code === 0 ? `1 take became ${sum ? sum.clips : '?'} clip(s).` : `exit ${lab.code}: ${H.tail(lab.stdout + ' ' + lab.stderr, 300)}`, 'Run "node label.mjs" against a test profile and read the message.');
    r = await J('GET', '/api/review/clips'); const clip = r.json && r.json.clips && r.json.clips[0];
    step('review', 'Review: clip listed', r.status === 200 && !!clip && clip.approved === true, `${r.json && r.json.counts ? r.json.counts.total : 0} clip(s), scripted text auto-approved.`);
    if (clip) {
      r = await post('/api/review/clip/' + clip.clip_id, { text: 'Open the folder now.', approved: true }); step('review2', 'Review: edit a clip', r.status === 200 && r.json.text === 'Open the folder now.', `HTTP ${r.status}`);
      r = await J('GET', '/clip/' + clip.clip_id, { headers: { Range: 'bytes=0-99' } }); step('clip', 'Play a clip (range request)', r.status === 206, `HTTP ${r.status}`);
    }
    r = await post('/api/words', { add: ['Zebra Corp'], make_phrases: false }); step('words', 'My words: add', r.status === 200 && r.json.words.includes('Zebra Corp'), `HTTP ${r.status}`);
    r = await J('POST', '/api/inbox/upload?name=check.webm', { body: data, headers: { 'Content-Type': 'application/octet-stream' } }); step('upload', 'Inbox: upload', r.status === 200 && r.json.size === data.length, `HTTP ${r.status}`);
    r = await J('GET', '/api/inbox/status'); step('inbox', 'Inbox: status', r.status === 200 && r.json.files.some(f => f.name === 'check.webm') && !!r.json.job, `HTTP ${r.status}`);
    r = await J('GET', '/api/model/status'); step('model', 'Model: status', r.status === 200 && typeof r.json.ready === 'boolean' && !!r.json.data, `HTTP ${r.status}`);
    r = await J('GET', '/api/health?full=1'); step('health', 'Health endpoint', r.status === 200 && Array.isArray(r.json.checks) && ['ok', 'warn', 'fail'].includes(r.json.state), r.json ? `state ${r.json.state}, ${r.json.checks.length} checks` : `HTTP ${r.status}`);
    // protections
    r = await J('GET', '/api/takes', { host: 'evil.example.com' }); step('host', 'Blocks a wrong Host header', r.status === 403 && !!r.json, `HTTP ${r.status}`, 'The server must only answer 127.0.0.1 and localhost (DNS rebinding protection).');
    r = await J('POST', '/api/take/start', { body: '{"tag":"cloud-safe"}', headers: { Origin: 'http://evil.example.com', 'Content-Type': 'application/json' } }); step('origin', 'Blocks a foreign Origin on writes', r.status === 403 && !!r.json, `HTTP ${r.status}`, 'Cross-site pages must not be able to write recordings.');
    const hs = [await J('GET', '/api/nope'), await J('GET', '/nothing-here.html'), await J('POST', '/api/take/start', { body: '{bad', headers: { 'Content-Type': 'application/json' } }), await J('GET', '/media/not-an-id'), await J('GET', '/api/take/t-20200101-000000-001/chunk')];
    const nonJson = hs.filter(x => !(x.headers && /json/.test(x.headers['content-type'] || '') && x.json && typeof x.json.error === 'string'));
    step('json', 'Errors are JSON, not HTML', nonJson.length === 0, nonJson.length ? `${nonJson.length} of ${hs.length} error replies were not JSON ({status: ${nonJson.map(x => x.status).join(',')}}).` : `${hs.length} error replies all JSON (${hs.map(x => x.status).join(', ')}).`, 'Every error must come back as {"error": "..."}.');
  } catch (e) { add('Integration', 'int.crash', 'Integration run', 'fail', 'The check itself crashed: ' + e.message, 'Run "node test-server.mjs" for details.'); }
  finally { try { child && child.kill(); } catch {} await new Promise(r => setTimeout(r, 400)); try { fs.rmSync(tmp, { recursive: true, force: true }); } catch {} }
}

/* ---------- run ---------- */
await compileChecks();
await toolingChecks();
await checksumChecks();
await dataSection();
if (!QUICK && !has('--no-integration')) await integrationChecks();
else add('Integration', 'int.skipped', 'Integration', 'ok', QUICK ? 'Skipped (--quick).' : 'Skipped (--no-integration).');

const state = H.worst(out), counts = { ok: 0, warn: 0, fail: 0 }; out.forEach(c => counts[c.status]++);
const result = { ok: state !== 'fail', state, counts, elapsed: Math.round((Date.now() - t0) / 100) / 10, quick: QUICK, profile: optv('--profile') || PF.activeSlug(), checks: out };
if (JSON_OUT) console.log(JSON.stringify(result, null, 2));
else {
  const mark = { ok: ' OK ', warn: 'WARN', fail: 'FAIL' }; let sec = '';
  for (const c of out) {
    if (c.section !== sec) { sec = c.section; console.log(`\n== ${sec} ==`); }
    console.log(`[${mark[c.status]}] ${c.title}${c.detail ? ' - ' + c.detail : ''}`);
    if (c.status !== 'ok' && (HINTS || c.status === 'fail') && c.fix) console.log(`       fix: ${c.fix}`);
  }
  console.log(`\n${counts.ok} ok, ${counts.warn} warnings, ${counts.fail} failed in ${result.elapsed}s${!HINTS && counts.warn ? ' (use --fix-hints to see how to fix warnings)' : ''}`);
}
process.exit(result.ok ? 0 : 1);
