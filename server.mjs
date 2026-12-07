import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn, spawnSync } from 'node:child_process';
import { pipeline } from 'node:stream/promises';
import { Transform } from 'node:stream';
import * as PF from './paths.mjs';
import * as H from './health.mjs';
import { createRequire } from 'node:module';
const updater = createRequire(import.meta.url)('./electron/updater.js');

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC = path.join(ROOT, 'public');
let DATA, TRASH, DATASET, INBOX, TRANSCRIPTS, WORK, PROFILE = null; // set by applyProfile()
const CLIP_RE = /^t-\d{8}-\d{6}-\d{3}-\d{3}$/;
const TYPES = new Set(['spoken-natural', 'spoken-scripted', 'silent-scripted', 'silent-free']);
const PROMPTS = path.join(ROOT, 'prompts');
const HOST = '127.0.0.1';
let PORT = 5173;
const okHost = (h) => h === `127.0.0.1:${PORT}` || h === `localhost:${PORT}`;
const okOrigin = (o) => o === `http://127.0.0.1:${PORT}` || o === `http://localhost:${PORT}`;
const INBOX_EXT = new Set(['.mp4', '.mkv', '.webm', '.mov', '.avi']);
const INBOX_CAP = 8 * 1024 ** 3;
let PY = process.env.LIP_ENGINE_PY || path.join(ROOT, 'ml', '.venv', 'Scripts', 'python.exe');
const TSCRIPT = path.join(ROOT, 'ml', 'transcribe_inbox.py');
let FFMPEG = PF.ffmpegPath(ROOT);
// The installed app finishes its first-run engine setup while running: re-read the engine locations from the environment.
export function refreshEngine() { PY = process.env.LIP_ENGINE_PY || path.join(ROOT, 'ml', '.venv', 'Scripts', 'python.exe'); FFMPEG = PF.ffmpegPath(ROOT); }
let opts = {};
const TAGS = new Set(['local-only', 'cloud-safe']);
const ID_RE = /^t-\d{8}-\d{6}-\d{3}$/;
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.jpg': 'image/jpeg', '.ico': 'image/x-icon', '.txt': 'text/plain; charset=utf-8', '.webm': 'video/webm', '.woff2': 'font/woff2' };

const index = new Map(); // id -> {tag, date}
function applyProfile(slug) {
  const p = PF.resolveProfile(slug);
  PROFILE = p; DATA = p.data; TRASH = p.trash; DATASET = p.dataset; INBOX = p.inbox; TRANSCRIPTS = p.transcripts; WORK = p.work;
  index.clear(); durCache.clear(); durQueue.length = 0;
}
const queues = new Map(); // id -> promise chain
const pad = (n) => String(n).padStart(2, '0');

class HttpError extends Error { constructor(status, msg) { super(msg); this.status = status; } }
// Kill a child we started plus its own children (the pipeline spawns node/ffmpeg). Only ever called with our own child.
function killTree(child) {
  if (!child || !child.pid) return;
  try { if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, timeout: 5000 }); else child.kill('SIGKILL'); } catch { try { child.kill(); } catch {} }
}
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
// Plain-language text for low-level file errors so the UI never shows "EBUSY: resource busy ..." alone.
const FS_MSG = { ENOSPC: 'The disk is full.', EACCES: 'Windows denied access to a file.', EPERM: 'Windows denied access to a file.', EBUSY: 'A file is in use by another program.', ENOENT: 'A file or folder was not found.', EMFILE: 'Too many files are open.', EIO: 'The disk reported a read/write error.' };
const paths = (id, tag, date) => { const d = path.join(DATA, tag, date); return { dir: d, webm: path.join(d, id + '.webm'), json: path.join(d, id + '.json') }; };
const entry = (id) => {
  if (!ID_RE.test(id)) throw new HttpError(400, 'invalid id');
  const e = index.get(id); if (!e) throw new HttpError(404, 'take not found');
  return { ...e, ...paths(id, e.tag, e.date) };
};

async function scan() {
  for (const tag of TAGS) {
    let dates = []; try { dates = await fsp.readdir(path.join(DATA, tag)); } catch { continue; }
    for (const date of dates) {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) continue;
      for (const f of await fsp.readdir(path.join(DATA, tag, date)).catch(() => [])) {
        const m = /^(t-\d{8}-\d{6}-\d{3})\.json$/.exec(f); if (m) index.set(m[1], { tag, date });
      }
    }
  }
}

function newId() {
  const n = new Date();
  const base = `t-${n.getFullYear()}${pad(n.getMonth() + 1)}${pad(n.getDate())}-${pad(n.getHours())}${pad(n.getMinutes())}${pad(n.getSeconds())}`;
  for (let i = 1; i < 1000; i++) {
    const id = `${base}-${String(i).padStart(3, '0')}`;
    if (!index.has(id)) return { id, date: `${n.getFullYear()}-${pad(n.getMonth() + 1)}-${pad(n.getDate())}` };
  }
  throw new HttpError(500, 'id space exhausted');
}

const readBody = (req, limit) => new Promise((res, rej) => {
  const parts = []; let len = 0;
  req.on('data', c => { len += c.length; if (len > limit) { rej(new HttpError(413, 'body too large')); req.destroy(); } else parts.push(c); });
  req.on('end', () => res(Buffer.concat(parts)));
  req.on('error', rej);
});
const readJson = async (req) => {
  const b = await readBody(req, 1 << 20); if (!b.length) return {};
  try { const o = JSON.parse(b.toString('utf8')); if (!o || typeof o !== 'object' || Array.isArray(o)) throw 0; return o; }
  catch { throw new HttpError(400, 'invalid JSON body'); }
};
const page = (url) => { const l = parseInt(url.searchParams.get('limit'), 10), o = parseInt(url.searchParams.get('offset'), 10); return { limit: l > 0 ? Math.min(l, 500) : 0, offset: o > 0 ? o : 0 }; };
const send = (res, status, obj, extra) => {
  if (res.headersSent || res.writableEnded) return;
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...(extra || {}) });
  res.end(JSON.stringify(obj));
};
const readMeta = async (p) => JSON.parse(await fsp.readFile(p, 'utf8'));
const writeMeta = (p, m) => fsp.writeFile(p, JSON.stringify(m, null, 2));
const queue = (id, fn) => {
  const p = (queues.get(id) || Promise.resolve()).then(fn);
  const q = p.catch(() => {});
  queues.set(id, q);
  q.then(() => { if (queues.get(id) === q) queues.delete(id); });
  return p;
};
const PROTECTED = ['id', 'tag', 'created_at'];

async function loadPrompts() {
  const sets = [];
  for (const f of (await fsp.readdir(PROMPTS).catch(() => [])).filter(f => f.endsWith('.txt')).sort()) {
    const name = f.slice(0, -4);
    const prompts = (await fsp.readFile(path.join(PROMPTS, f), 'utf8')).split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#'));
    sets.push({ name, defaultTag: /^(personal|silent)/i.test(name) ? 'local-only' : 'cloud-safe', prompts });
  }
  return { sets };
}

async function serveStatic(req, res, urlPath) {
  let rel; try { rel = decodeURIComponent(urlPath); } catch { throw new HttpError(400, 'bad path'); }
  if (rel.includes('\0')) throw new HttpError(400, 'bad path');
  if (rel === '/' || rel === '') rel = '/train.html';
  const file = path.resolve(PUBLIC, '.' + rel);
  if (file !== PUBLIC && !file.startsWith(PUBLIC + path.sep)) throw new HttpError(403, 'forbidden');
  let st; try { st = await fsp.stat(file); } catch { throw new HttpError(404, 'not found'); }
  if (!st.isFile()) throw new HttpError(404, 'not found');
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file).toLowerCase()] || 'application/octet-stream', 'Content-Length': st.size, 'Cache-Control': 'no-store' });
  if (req.method === 'HEAD') return res.end();
  fs.createReadStream(file).pipe(res);
}

async function serveMedia(req, res, id) { const e = entry(id); return serveFile(req, res, e.webm, 'video/webm'); }

async function serveFile(req, res, file, type) {
  let st; try { st = await fsp.stat(file); } catch { throw new HttpError(404, 'media missing'); }
  const size = st.size, h = { 'Content-Type': type, 'Accept-Ranges': 'bytes', 'Cache-Control': 'no-store' };
  let start = 0, end = size - 1, status = 200;
  const r = req.headers.range;
  if (r) {
    const m = /^bytes=(\d*)-(\d*)$/.exec(r.trim());
    if (!m || (m[1] === '' && m[2] === '')) { res.writeHead(416, { ...h, 'Content-Range': `bytes */${size}` }); return res.end(); }
    if (m[1] === '') { start = Math.max(0, size - Number(m[2])); }
    else { start = Number(m[1]); if (m[2] !== '') end = Math.min(end, Number(m[2])); }
    if (start >= size || start > end) { res.writeHead(416, { ...h, 'Content-Range': `bytes */${size}` }); return res.end(); }
    status = 206; h['Content-Range'] = `bytes ${start}-${end}/${size}`;
  }
  h['Content-Length'] = size === 0 ? 0 : end - start + 1;
  res.writeHead(status, h);
  if (size === 0 || req.method === 'HEAD') return res.end();
  fs.createReadStream(file, { start, end }).pipe(res);
}

const manifestFile = (tag) => path.join(DATASET, tag, 'manifest.jsonl');
async function readManifest(tag) {
  let t; try { t = await fsp.readFile(manifestFile(tag), 'utf8'); } catch { return []; }
  return t.split(/\r?\n/).filter(Boolean).map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
}
async function findClip(id) {
  if (!CLIP_RE.test(id)) throw new HttpError(400, 'invalid clip id');
  for (const tag of TAGS) { const c = (await readManifest(tag)).find(r => r.clip_id === id); if (c) return { tag, clip: c }; }
  throw new HttpError(404, 'clip not found');
}

/* ---------- inbox ---------- */
const job = { running: false, child: null, started: 0, current: '', pct: 0, error: '', log: [], files: new Map() };
const durCache = new Map(); let durBusy = false; const durQueue = [];
const stemOf = (n) => n.slice(0, n.length - path.extname(n).length);

function safeInboxName(raw) {
  if (!raw || raw.length > 200 || /[\\/\0:]/.test(raw) || raw.includes('..') || raw.startsWith('.')) throw new HttpError(400, 'invalid file name');
  const ext = path.extname(raw).toLowerCase();
  if (!INBOX_EXT.has(ext)) throw new HttpError(400, 'unsupported file type (mp4, mkv, webm, mov, avi)');
  let stem = raw.slice(0, raw.length - ext.length).replace(/[^\w .()\-\[\]]/g, '_').replace(/[ .]+$/, '').trim();
  if (!stem) stem = 'video';
  if (/^(con|prn|aux|nul|com\d|lpt\d)$/i.test(stem)) stem = '_' + stem;
  return stem + ext;
}
async function uniqueInbox(name) {
  const ext = path.extname(name), stem = stemOf(name);
  for (let i = 1; i < 1000; i++) {
    const n = i === 1 ? name : `${stem}-${i}${ext}`;
    try { await fsp.access(path.join(INBOX, n)); } catch { return n; }
  }
  throw new HttpError(500, 'too many duplicates');
}
async function inboxUpload(req, res, url) {
  const name = safeInboxName(url.searchParams.get('name') || '');
  const len = Number(req.headers['content-length'] || 0);
  if (len > INBOX_CAP) throw new HttpError(413, 'file too large (8 GB cap)');
  await fsp.mkdir(TRANSCRIPTS, { recursive: true });
  const final = await uniqueInbox(name), tmp = path.join(INBOX, final + '.part');
  let n = 0;
  const counter = new Transform({ transform(c, _e, cb) { n += c.length; cb(n > INBOX_CAP ? new HttpError(413, 'file too large (8 GB cap)') : null, c); } });
  try { await pipeline(req, counter, fs.createWriteStream(tmp)); }
  catch (e) { await fsp.rm(tmp, { force: true }); throw e; }
  if (!n) { await fsp.rm(tmp, { force: true }); throw new HttpError(400, 'empty upload'); }
  await fsp.rename(tmp, path.join(INBOX, final));
  return send(res, 200, { name: final, size: n });
}
function ffprobeDuration(file) {
  return new Promise((resolve) => {
    let err = ''; let c;
    try { c = spawn(FFMPEG, ['-hide_banner', '-i', file], { windowsHide: true }); } catch { return resolve(0); }
    const t = setTimeout(() => { try { c.kill(); } catch {} resolve(0); }, 20000);
    c.stderr.on('data', d => { err += d; }); c.on('error', () => { clearTimeout(t); resolve(0); });
    c.on('close', () => { clearTimeout(t); const m = /Duration: (\d+):(\d+):(\d+(?:\.\d+)?)/.exec(err); resolve(m ? +m[1] * 3600 + +m[2] * 60 + +m[3] : 0); });
  });
}
async function pumpDur() {
  if (durBusy) return; durBusy = true;
  try { while (durQueue.length) { const [key, file] = durQueue.shift(); durCache.set(key, await ffprobeDuration(file)); } } finally { durBusy = false; }
}
async function inboxList() {
  const names = (await fsp.readdir(INBOX).catch(() => [])).filter(f => INBOX_EXT.has(path.extname(f).toLowerCase())).sort();
  const files = [];
  for (const name of names) {
    let st; try { st = await fsp.stat(path.join(INBOX, name)); } catch { continue; }
    if (!st.isFile()) continue;
    const key = `${name}|${st.size}|${st.mtimeMs}`;
    if (!durCache.has(key) && !durQueue.some(q => q[0] === key)) { durQueue.push([key, path.join(INBOX, name)]); pumpDur(); }
    const j = job.files.get(name);
    let status = 'new', text = '', pct = 0, error = '';
    const duration = durCache.get(key) || j?.duration || null;
    const tf = path.join(TRANSCRIPTS, stemOf(name) + '.txt');
    if (j && (j.status === 'start' || j.status === 'progress')) { status = 'transcribing'; pct = j.pct || 0; }
    else if (j && j.status === 'error') { status = 'error'; error = j.error || 'failed'; }
    else { try { text = (await fsp.readFile(tf, 'utf8')).slice(0, 50000).trim(); status = 'done'; } catch { if (j && j.status === 'done') { status = 'done'; text = j.text || ''; } } }
    if (status === 'done' && !text && j?.text) text = j.text;
    files.push({ name, size: st.size, mtime: st.mtime.toISOString(), status, pct, duration, text, error });
  }
  return files.sort((x, y) => y.mtime.localeCompare(x.mtime));
}
function missingModel() { return !fs.existsSync(PY) || !fs.existsSync(TSCRIPT); }
function jobPublic() { return { running: job.running, started: job.started, step: job.step, done: [...job.files.values()].filter(f => f.status === 'done').length, total: job.files.size, current: job.current, pct: job.pct, error: job.error, log: job.log.slice(-8), missing: missingModel() }; }
function onJobLine(line) {
  line = line.trim(); if (!line) return;
  let o; try { o = JSON.parse(line); } catch { job.log.push(line.slice(0, 300)); return; }
  if (!o || typeof o !== 'object' || typeof o.file !== 'string') return;
  const name = path.basename(o.file), cur = job.files.get(name) || {};
  const st = ['start', 'progress', 'done', 'error'].includes(o.status) ? o.status : cur.status;
  const next = { ...cur, status: st };
  if (typeof o.pct === 'number') next.pct = o.pct;
  if (typeof o.text === 'string') next.text = o.text;
  if (typeof o.duration === 'number') next.duration = o.duration;
  if (typeof o.step === 'string') job.step = o.step.slice(0, 80);
  if (st === 'error') next.error = String(o.error || o.text || 'failed').slice(0, 300);
  if (st === 'done') next.pct = 100;
  job.files.set(name, next);
  if (st === 'start' || st === 'progress') { job.current = name; job.pct = next.pct || 0; }
}
function startTranscribe() {
  if (job.running) throw new HttpError(409, 'a transcription job is already running');
  if (missingModel()) return { started: false, missing: true, message: 'Model not installed yet' };
  job.running = true; job.error = ''; job.log = []; job.current = ''; job.pct = 0; job.files = new Map(); job.started = Date.now(); job.step = '';
  let child;
  try {
    child = spawn(PY, [TSCRIPT, '--input', INBOX, '--output', TRANSCRIPTS], { cwd: ROOT, windowsHide: true, env: { ...process.env, ...(PROFILE.slug === 'default' ? {} : { LIP_PROFILE_DIR: PROFILE.dir }), PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8' } });
  } catch (e) { job.running = false; job.error = H.spawnProblem(e, 'the transcriber'); return { started: false, missing: true, message: job.error }; }
  job.child = child; let buf = '', errTail = '';
  child.stdout.on('data', d => { buf += d.toString('utf8'); let i; while ((i = buf.indexOf('\n')) >= 0) { onJobLine(buf.slice(0, i)); buf = buf.slice(i + 1); } });
  child.stderr.on('data', d => { const t = d.toString('utf8').trim(); job.log.push(t.slice(-300)); errTail = (errTail + ' ' + t).slice(-600); });
  const end = (code, err) => {
    if (job.child !== child) return;
    clearInterval(watch);
    try {
      if (buf) onJobLine(buf);
      for (const [k, v] of job.files) if (v.status === 'start' || v.status === 'progress') job.files.set(k, { ...v, status: 'error', error: 'job ended unexpectedly' });
      if (err) job.error = err; else if (code) job.error = ('The transcriber stopped (exit ' + code + '). ' + H.tail(errTail, 200)).trim();
    } finally { job.running = false; job.child = null; job.current = ''; }
  };
  // Whatever happens to the child (crash, kill from Task Manager, missing close event), the job cannot stay "running".
  const watch = setInterval(() => { if (child.pid && !alive(child.pid)) setTimeout(() => end(null, 'The transcriber stopped unexpectedly.'), 1500); }, 5000); watch.unref?.();
  child.on('error', e => end(1, H.spawnProblem(e, 'the transcriber')));
  child.on('exit', (code) => setTimeout(() => end(code), 2500).unref?.());
  child.on('close', (code, sig) => end(code, !code && sig ? 'The transcriber was stopped (' + sig + ').' : undefined));
  return { started: true };
}
function runBin(bin, args) {
  return new Promise((resolve) => {
    let c; try { c = spawn(bin, args, { windowsHide: true, stdio: 'ignore' }); } catch { return resolve(false); }
    const t = setTimeout(() => { try { c.kill(); } catch {} resolve(false); }, 10 * 60 * 1000);
    c.on('error', () => { clearTimeout(t); resolve(false); }); c.on('close', code => { clearTimeout(t); resolve(code === 0); });
  });
}
async function takeToInbox(id) {
  const e = entry(id); const meta = await readMeta(e.json);
  if (!String(meta.type).startsWith('silent')) throw new HttpError(400, 'only silent takes');
  await fsp.mkdir(TRANSCRIPTS, { recursive: true });
  for (const ext of ['.mkv', '.webm']) if (fs.existsSync(path.join(INBOX, id + ext))) return { name: id + ext, existed: true };
  const mkv = path.join(WORK, id + '.mkv'), out = path.join(INBOX, id + '.mkv');
  if (fs.existsSync(mkv)) { await fsp.copyFile(mkv, out); return { name: id + '.mkv' }; }
  if (fs.existsSync(FFMPEG) && await runBin(FFMPEG, ['-hide_banner', '-loglevel', 'error', '-y', '-i', e.webm, '-c', 'copy', out])) return { name: id + '.mkv' };
  await fsp.rm(out, { force: true });
  await fsp.copyFile(e.webm, path.join(INBOX, id + '.webm')); return { name: id + '.webm', remuxed: false };
}
async function openInbox() {
  await fsp.mkdir(INBOX, { recursive: true });
  if (opts.openPath) { const err = await opts.openPath(INBOX); if (!err) return; }
  const c = spawn('explorer.exe', [INBOX], { detached: true, stdio: 'ignore' }); c.on('error', () => {}); c.unref();
}
async function inboxApi(req, res, url) {
  const p = url.pathname, m = req.method;
  if (p === '/api/inbox/upload' && m === 'POST') return inboxUpload(req, res, url);
  if (p === '/api/inbox/status' && m === 'GET') { const all = await inboxList(), pg = page(url); return send(res, 200, { files: pg.limit ? all.slice(pg.offset, pg.offset + pg.limit) : all, total: all.length, job: jobPublic() }); }
  if (p === '/api/inbox/transcribe' && m === 'POST') return send(res, 200, startTranscribe());
  if (p === '/api/inbox/open' && m === 'POST') { await openInbox(); return send(res, 200, { ok: true }); }
  if (p === '/api/inbox/from-take' && m === 'POST') { const { id } = await readJson(req); return send(res, 200, await takeToInbox(String(id || ''))); }
  throw new HttpError(404, 'unknown API route');
}

/* ---------- model pipeline ---------- */
const PIPE = path.join(ROOT, 'ml', 'run_pipeline.py');
const STAGES = ['label', 'benchmark', 'features', 'train'];
const REFINE = path.join(ROOT, 'ml', 'refine.py'), RSTAGES = ['label', 'features', 'train'], EVERY = 20;
const mjob = { mode: 'full', running: false, child: null, started: 0, finished: 0, stages: {}, log: [], error: '', failedStage: '', wer: {}, done: false };
const modelsDir = () => (PROFILE.slug === 'default' ? path.join(ROOT, 'ml', 'models') : PROFILE.models);
const modelReady = () => !!PROFILE && ['latest.json', 'residual.json'].some((f) => fs.existsSync(path.join(modelsDir(), f)));
async function trainingData() {
  const d = { silent_min: 0, spoken_min: 0, takes: 0, clips: 0, approved: 0 };
  for (const [id, e] of index) {
    let t; try { t = await readMeta(paths(id, e.tag, e.date).json); } catch { continue; }
    if (t.status !== 'done' || !(t.prompt_text || t.type === 'spoken-natural')) continue;
    d.takes++; d[String(t.type).startsWith('spoken') ? 'spoken_min' : 'silent_min'] += (t.duration_s || 0) / 60;
  }
  for (const tag of TAGS) for (const r of await readManifest(tag)) { d.clips++; if (r.approved && !r.excluded) d.approved++; }
  return d;
}
const LEVELS = [[0, 'Rookie'], [20, 'Warming up'], [50, 'Getting the hang of it'], [100, 'Regular'], [175, 'Dialed in'], [275, 'Sharp'], [400, 'Veteran'], [600, 'Expert'], [850, 'Master'], [1200, 'Legend']];
function levelOf(n) {
  let i = 0; while (i + 1 < LEVELS.length && n >= LEVELS[i + 1][0]) i++;
  const nx = LEVELS[i + 1];
  return { level: i, level_name: LEVELS[i][1], level_from: LEVELS[i][0], level_next: nx ? nx[0] : null, level_pct: nx ? Math.round((n - LEVELS[i][0]) / (nx[0] - LEVELS[i][0]) * 100) : 100 };
}
async function retrainInfo() {
  let last = { clips: 0, time: 0 }; try { last = JSON.parse(await fsp.readFile(path.join(modelsDir(), 'last-train.json'), 'utf8')); } catch {}
  let auto = true; try { auto = JSON.parse(await fsp.readFile(path.join(modelsDir(), 'auto.json'), 'utf8')).auto !== false; } catch {}
  let n = 0; for (const tag of TAGS) for (const r of await readManifest(tag)) if (r.approved && !r.excluded) n++;
  // Fresh recordings only become clips when the label step runs inside a retrain, so also count raw takes saved since the last training.
  let raw = 0; try { const t0 = (last.time || 0) * 1000; for (const tag of TAGS) { const td = path.join(DATA, tag); for (const day of await fsp.readdir(td).catch(() => [])) { const dd = path.join(td, day); for (const f of await fsp.readdir(dd).catch(() => [])) if (f.endsWith('.json') && fs.statSync(path.join(dd, f)).mtimeMs > t0) raw++; } } } catch {}
  n = Math.max(n, (last.clips || 0) + raw);
  const since = Math.max(0, n - (last.clips || 0));
  return { every: EVERY, clips: n, trained_on: last.clips || 0, since, ...levelOf(n), last_time: last.time || 0, auto };
}
async function autoRetrainTick() {
  try {
    if (!PROFILE || mjob.running || job.running) return;
    const r = await retrainInfo(); if (!r.auto || r.since < EVERY) return;
    if (Date.now() - (mjob.finished || 0) < 10 * 60 * 1000) return;   // at most one automatic run per 10 minutes
    await startModel('refine');
  } catch {}
}
setInterval(autoRetrainTick, 60 * 1000).unref?.();
async function modelStatus() {
  const SG = mjob.mode === 'refine' ? RSTAGES : STAGES, total = SG.length;
  const done = SG.filter(k => mjob.stages[k]?.status === 'done').length, cur = SG.find(k => mjob.stages[k] && mjob.stages[k].status !== 'done');
  const overall = mjob.running || mjob.done ? Math.min(100, Math.round((done + ((mjob.stages[cur]?.pct || 0) / 100)) / total * 100)) : 0;
  let latest = null; try { latest = JSON.parse(await fsp.readFile(path.join(modelsDir(), 'latest.json'), 'utf8')); } catch {}
  return { running: mjob.running, done: mjob.done, stages: mjob.stages, stage: cur || '', pct: mjob.done ? 100 : overall, log: mjob.log.slice(-60), error: mjob.error, failed_stage: mjob.failedStage,
    elapsed: mjob.started ? Math.round(((mjob.running ? Date.now() : mjob.finished) - mjob.started) / 1000) : 0, ready: modelReady(), wer: mjob.wer, latest, data: await trainingData(), mode: mjob.mode, retrain: await retrainInfo(),
    env_missing: !fs.existsSync(PY) || !fs.existsSync(PIPE) };
}
function onModelLine(line) {
  line = line.trim(); if (!line) return;
  let o; try { o = JSON.parse(line); } catch {
    mjob.log.push(line.slice(0, 300));
    if (mjob.mode === 'refine') {   // refine.py prints plain text: ">> label.mjs", ">> extract_features.py", ">> train_residual.py", "... | 40%"
      const sm = /^>> (\S+)/.exec(line), MAP = { 'label.mjs': 'label', 'extract_features.py': 'features', 'train_residual.py': 'train' };
      if (sm && MAP[sm[1]]) { for (const k of RSTAGES) { const c = mjob.stages[k]; if (c && c.status !== 'done') { c.status = 'done'; c.pct = 100; } } mjob.stages[MAP[sm[1]]] = { status: 'start', pct: 0 }; }
      const pm = /\| (\d+)%\s*$/.exec(line); if (pm && mjob.stages.train) mjob.stages.train.pct = +pm[1];
    }
    return;
  }
  if (!o || typeof o !== 'object' || typeof o.stage !== 'string') return;
  if (o.stage === 'done') { if (o.status === 'done') mjob.done = true; if (o.line) mjob.log.push(String(o.line).slice(0, 300)); return; }
  const cur = mjob.stages[o.stage] || { status: 'start', pct: 0 };
  if (['start', 'done', 'error'].includes(o.status)) cur.status = o.status;
  if (typeof o.pct === 'number') cur.pct = Math.max(0, Math.min(100, o.pct));
  if (o.status === 'done') cur.pct = 100;
  mjob.stages[o.stage] = cur;
  if (o.line) {
    const l = String(o.line).slice(0, 300); mjob.log.push(l);
    if (o.status === 'error') { mjob.error = l; mjob.failedStage = o.stage; }
    const m = /(spoken|silent)[^\n]*?\bWER\b[^0-9]{0,6}([0-9]+(?:\.[0-9]+)?)/i.exec(l);
    if (m && o.stage === 'benchmark' && mjob.wer.before == null && m[1].toLowerCase() === 'silent') mjob.wer.before = parseFloat(m[2]);
  }
}
async function startModel(mode = 'full') {
  if (mjob.running) throw new HttpError(409, 'a model build is already running');
  if (job.running) throw new HttpError(409, 'wait for the running transcription to finish');
  if (!fs.existsSync(PY) || !fs.existsSync(mode === 'refine' ? REFINE : PIPE)) return { started: false, missing: true, message: 'Model tools are not installed yet' };
  if (!fs.existsSync(FFMPEG)) return { started: false, missing: true, blocked: true, message: 'ffmpeg is missing, so clips cannot be cut. Reinstall Lip Recorder or set FFMPEG to its path.' };
  Object.assign(mjob, { mode, running: true, done: false, started: Date.now(), finished: 0, stages: {}, log: [], error: '', failedStage: '', wer: {} });
  const env = { ...process.env, PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8', NODE_BIN: process.execPath };
  if (process.versions.electron) env.ELECTRON_RUN_AS_NODE = '1';
  if (PROFILE.slug !== 'default') env.LIP_PROFILE_DIR = PROFILE.dir; else delete env.LIP_PROFILE_DIR;
  let child;
  try { child = spawn(PY, mode === 'refine' ? [REFINE] : [PIPE], { cwd: mode === 'refine' ? path.join(ROOT, 'ml') : ROOT, windowsHide: true, env }); }
  catch (e) { mjob.running = false; return { started: false, missing: true, message: H.spawnProblem(e, 'the model tools') }; }
  mjob.child = child; let buf = '', errTail = '';
  child.stdout.on('data', d => { buf += d.toString('utf8'); let i; while ((i = buf.indexOf('\n')) >= 0) { onModelLine(buf.slice(0, i)); buf = buf.slice(i + 1); } });
  child.stderr.on('data', d => { const t = d.toString('utf8').trim(); mjob.log.push(t.slice(-300)); errTail = (errTail + ' ' + t).slice(-600); });
  const end = async (code, err) => {
    if (mjob.child !== child) return;
    mjob.child = null; clearInterval(watch); // claim the end exactly once (the awaits below must not let a second event in)
    try {
      if (buf) onModelLine(buf);
      if (err) { mjob.error = mjob.error || err; mjob.failedStage = mjob.failedStage || STAGES.find(k => mjob.stages[k] && mjob.stages[k].status !== 'done') || 'label'; }
      else if (code && !mjob.error) { mjob.error = ('The build stopped unexpectedly (exit ' + code + '). ' + H.tail(errTail, 200)).trim(); mjob.failedStage = STAGES.find(k => mjob.stages[k] && mjob.stages[k].status !== 'done') || ''; }
      if (!code && !err) mjob.done = true;
      try { const l = JSON.parse(await fsp.readFile(path.join(modelsDir(), 'latest.json'), 'utf8')); const w = l.val && (l.val.wer ?? l.val.silent_wer); if (typeof w === 'number') mjob.wer.after = w; } catch {}
    } finally { mjob.running = false; mjob.finished = Date.now(); }
  };
  const watch = setInterval(() => { if (child.pid && !alive(child.pid)) setTimeout(() => end(null, 'The model build stopped unexpectedly.'), 1500); }, 5000); watch.unref?.();
  child.on('error', e => end(1, H.spawnProblem(e, 'the model tools')));
  child.on('exit', (code) => setTimeout(() => end(code), 2500).unref?.());
  child.on('close', (code, sig) => end(code, !code && sig ? 'The model build was stopped (' + sig + ').' : undefined));
  return { started: true };
}

/* ---------- health ---------- */
const hcache = { key: '', t: 0, body: null, pending: null };
async function buildHealth(full) {
  const t0 = Date.now(), slug = PROFILE ? PROFILE.slug : null;
  const safe = (id, group, title, fn) => Promise.resolve().then(fn).catch(e => [H.mk(id, group, title, 'warn', 'This check could not run: ' + (e && e.message || e), 'Press Run checks again. If it keeps failing, restart the app.')]);
  const parts = await Promise.all([
    safe('prog.internal', 'Program', 'Program checks', () => H.programChecks({ root: ROOT, ffmpeg: FFMPEG, py: PY, dataDir: PROFILE ? PROFILE.dir : ROOT })),
    safe('data.internal', 'Your recordings', 'Recording checks', async () => PROFILE ? [await H.metaCheck(PROFILE), ...await H.dataChecks(PROFILE, { ffmpeg: FFMPEG, deep: full })] : []),
    safe('doctor.internal', 'Engine', 'Engine self-check', () => H.doctorChecks({ root: ROOT, py: PY, profileDir: PROFILE ? PROFILE.dir : undefined, script: process.env.LIP_DOCTOR_SCRIPT || undefined, quick: true })),
  ]);
  const checks = parts.flat(), state = H.worst(checks);
  return { ok: state !== 'fail', state, profile: slug, deep: !!full, generated: new Date().toISOString(), elapsed: Math.round((Date.now() - t0) / 100) / 10,
    blocking: checks.filter(c => c.blocking && c.status !== 'ok').map(c => ({ id: c.id, title: c.title, detail: c.detail })), checks };
}
async function healthApi(req, res, url) {
  if (req.method !== 'GET') throw new HttpError(405, 'method not allowed');
  const full = url.searchParams.get('full') === '1', key = PROFILE ? PROFILE.slug : '-';
  if (!full && hcache.body && hcache.key === key && Date.now() - hcache.t < 30000) return send(res, 200, { ...hcache.body, cached: true });
  if (!hcache.pending || hcache.pendingKey !== key || full) {
    hcache.pendingKey = key;
    const p = Promise.race([buildHealth(full), new Promise((_, rej) => setTimeout(() => rej(new Error('health checks took too long')), 60000).unref?.())])
      .then(b => { hcache.key = key; hcache.t = Date.now(); hcache.body = b; return b; }, e => ({ ok: true, state: 'warn', profile: key, deep: full, generated: new Date().toISOString(), elapsed: 60, blocking: [], checks: [H.mk('health.timeout', 'Program', 'Health checks', 'warn', e.message, 'Press Run checks again.')] }))
      .finally(() => { if (hcache.pending === p) hcache.pending = null; });
    hcache.pending = p;
  }
  return send(res, 200, await hcache.pending);
}

/* ---------- profiles ---------- */
const MODES = new Set(['silent', 'spoken']);
const str = (v, n) => (typeof v === 'string' ? v.trim().slice(0, n) : '');
function profileInfo() {
  const list = PF.listProfiles();
  const meta = PF.readMetaFile(PROFILE || PF.resolveProfile('default'));
  return { firstRun: !PROFILE, active: PROFILE ? { slug: PROFILE.slug, name: meta.name || (PROFILE.slug === 'default' ? 'Default' : PROFILE.slug), mode: meta.mode || 'silent', company: meta.company || '', role: meta.role || '', words: meta.words || [] } : null,
    profiles: list, personal: PROFILE ? PF.readPhrases(PROFILE) : [], model_ready: modelReady() };
}
async function profileApi(req, res, url) {
  const p = url.pathname, m = req.method;
  if (p === '/api/profile' && m === 'GET') return send(res, 200, profileInfo());
  if (p === '/api/model/status' && m === 'GET') { if (!PROFILE) throw new HttpError(409, 'no profile yet'); return send(res, 200, await modelStatus()); }
  if (p === '/api/model/auto' && m === 'POST') { if (!PROFILE) throw new HttpError(409, 'no profile yet'); const b = await readJson(req); await fsp.mkdir(modelsDir(), { recursive: true }); await fsp.writeFile(path.join(modelsDir(), 'auto.json'), JSON.stringify({ auto: b.auto !== false })); return send(res, 200, { ok: true }); }
  if (p === '/api/model/train' && m === 'POST') { if (!PROFILE) throw new HttpError(409, 'no profile yet'); { const b = await readJson(req).catch(() => ({})); return send(res, 200, await startModel(b && b.mode === 'refine' ? 'refine' : 'full')); } }
  if (p === '/api/profiles' && m === 'POST') {
    const b = await readJson(req);
    const name = str(b.name, 40); if (!name) throw new HttpError(400, 'name is required');
    if (!MODES.has(b.mode)) throw new HttpError(400, 'mode must be silent or spoken');
    let slug = PF.slugify(name) || 'profile', n = 1; const taken = new Set(PF.listProfiles().map(x => x.slug)); taken.add('default');
    const base = slug; while (taken.has(slug)) slug = `${base}-${++n}`.slice(0, 40);
    const prof = { name, mode: b.mode, created: new Date().toISOString(), company: str(b.company, 60), role: str(b.role, 60), words: PF.cleanWords(b.words) };
    PF.writeProfileFiles(PF.resolveProfile(slug), prof);
    if (job.running) throw new HttpError(409, 'finish the running transcription first');
    PF.setActive(slug); applyProfile(slug); await fsp.mkdir(TRASH, { recursive: true }); await scan();
    return send(res, 200, profileInfo());
  }
  if (p === '/api/profiles/activate' && m === 'POST') {
    const { slug } = await readJson(req);
    if (typeof slug !== 'string' || !PF.listProfiles().some(x => x.slug === slug)) throw new HttpError(404, 'profile not found');
    if (job.running) throw new HttpError(409, 'finish the running transcription first');
    PF.setActive(slug); applyProfile(slug); await fsp.mkdir(TRASH, { recursive: true }); await scan();
    return send(res, 200, profileInfo());
  }
  if (p === '/api/profile/mode' && m === 'POST') {
    if (!PROFILE) throw new HttpError(409, 'no active profile');
    const { mode } = await readJson(req); if (!MODES.has(mode)) throw new HttpError(400, 'mode must be silent or spoken');
    PF.writeMetaFile(PROFILE, { ...PF.readMetaFile(PROFILE), mode });
    return send(res, 200, profileInfo());
  }
  throw new HttpError(404, 'unknown API route');
}

const strList = (v, name) => {
  if (v === undefined) return [];
  if (!Array.isArray(v) || v.length > 1000 || v.some(x => typeof x !== 'string' || x.length > 400)) throw new HttpError(400, name + ' must be an array of strings');
  return v;
};
async function wordsApi(req, res) {
  if (req.method === 'GET') return send(res, 200, { words: PF.readWords(PROFILE), phrases_added: 0 });
  if (req.method !== 'POST') throw new HttpError(405, 'method not allowed');
  const b = await readJson(req);
  const add = strList(b.add, 'add'), remove = strList(b.remove, 'remove');
  if (b.make_phrases !== undefined && typeof b.make_phrases !== 'boolean') throw new HttpError(400, 'make_phrases must be true or false');
  return send(res, 200, PF.updateWords(PROFILE, { add, remove, makePhrases: b.make_phrases !== false }));
}

// ---- Live mode (Ctrl+Alt+N): settings, recent captures and corrections. Captures stay local-only in the profile.
const LIVE_DEFAULTS = { min_confidence: 0, save_captures: true, camera_index: 0 };
const liveCfgPath = () => path.join(PROFILE.dir, 'live.json');
const liveCapDir = () => path.join(PROFILE.dir, 'live-captures', 'local-only');
function liveCfg() { try { return { ...LIVE_DEFAULTS, ...JSON.parse(fs.readFileSync(liveCfgPath(), 'utf8').replace(/^\uFEFF/, '')) }; } catch { return { ...LIVE_DEFAULTS }; } }
async function liveApi(req, res, url) {
  const p = url.pathname, m = req.method;
  if (p === '/api/live' && m === 'GET') {
    let caps = 0, model = null;
    try { caps = (await fsp.readdir(liveCapDir())).filter((f) => f.endsWith('.json')).length; } catch {}
    try { model = JSON.parse(fs.readFileSync(path.join(PROFILE.dir, 'models', 'residual.json'), 'utf8')); } catch {}
    return send(res, 200, { config: liveCfg(), captures: caps, model, hotkeys: { toggle: 'Ctrl+Alt+N', typing: 'Ctrl+Alt+T', kill: 'Ctrl+Alt+K' } });
  }
  if (p === '/api/live/config' && m === 'POST') {
    const b = await readJson(req), c = liveCfg();
    if (b.min_confidence !== undefined) { const v = Number(b.min_confidence); if (!(v >= 0 && v <= 1)) throw new HttpError(400, 'min_confidence must be between 0 and 1'); c.min_confidence = v; }
    if (b.save_captures !== undefined) { if (typeof b.save_captures !== 'boolean') throw new HttpError(400, 'save_captures must be true or false'); c.save_captures = b.save_captures; }
    if (b.camera_index !== undefined) { const v = Number(b.camera_index); if (!Number.isInteger(v) || v < 0 || v > 9) throw new HttpError(400, 'camera_index must be 0-9'); c.camera_index = v; }
    PF.writeAtomic(liveCfgPath(), JSON.stringify(c, null, 2));
    return send(res, 200, { config: c, note: 'Applies the next time live mode starts.' });
  }
  if (p === '/api/live/test' && m === 'POST') {   // read one recorded clip with the live model and ALWAYS return what it says
    const body = await readBody(req, 128 << 20); if (!body.length) throw new HttpError(400, 'empty clip');
    const dir = path.join(PROFILE.dir, 'work'); await fsp.mkdir(dir, { recursive: true });
    const f = path.join(dir, 'live-test.webm'); await fsp.writeFile(f, body);
    const out = await new Promise((resolve) => {
      let o = '', e = ''; const c = spawn(PY, [path.join(ROOT, 'live', 'test_clip.py'), f], { cwd: path.join(ROOT, 'live'), windowsHide: true, env: { ...process.env, LIP_PROFILE_DIR: PROFILE.dir, PYTHONIOENCODING: 'utf-8' } });
      const t = setTimeout(() => { try { c.kill(); } catch {} resolve({ ok: false, error: 'Timed out after 3 minutes.' }); }, 180000);
      c.stdout.on('data', (d) => { o += d; }); c.stderr.on('data', (d) => { e += d; });
      c.on('error', (er) => { clearTimeout(t); resolve({ ok: false, error: 'Could not start the model engine: ' + er.message }); });
      c.on('close', () => { clearTimeout(t); try { const line = o.split('\n').map((x) => x.trim()).filter((x) => x.startsWith('{')).pop(); resolve(JSON.parse(line)); } catch { resolve({ ok: false, error: 'The model engine failed. ' + e.split('\n').map((x) => x.trim()).filter(Boolean).slice(-2).join(' ').slice(0, 300) }); } });
    });
    return send(res, 200, out);
  }
  if (p === '/api/live/captures' && m === 'GET') {
    let names = []; try { names = (await fsp.readdir(liveCapDir())).filter((f) => f.endsWith('.json')).sort().reverse().slice(0, 40); } catch {}
    const out = [];
    for (const f of names) { try { const j = JSON.parse(await fsp.readFile(path.join(liveCapDir(), f), 'utf8')); out.push({ id: f.slice(0, -5), text: j.text || '', confidence: j.confidence || 0, corrected_text: j.corrected_text || null, typed: !!j.typed }); } catch {} }
    return send(res, 200, { captures: out });
  }
  if (p === '/api/live/correct' && m === 'POST') {
    const b = await readJson(req), id = String(b.id || '');
    if (!/^[0-9]{8}-[0-9]{6}-[0-9]+$/.test(id)) throw new HttpError(400, 'bad capture id');
    const f = path.join(liveCapDir(), id + '.json');
    let j; try { j = JSON.parse(await fsp.readFile(f, 'utf8')); } catch { throw new HttpError(404, 'capture not found'); }
    const t = String(b.text ?? '').replace(/\s+/g, ' ').trim().slice(0, 400);
    j.corrected_text = t || null;
    PF.writeAtomic(f, JSON.stringify(j, null, 2));
    return send(res, 200, { ok: true });
  }
  throw new HttpError(404, 'not found');
}

async function api(req, res, url) {
  const p = url.pathname, m = req.method;
  if (updater.routes(req, res, url)) return;   // update check (answered before the profile check too)
  // First-run engine setup: answered before the profile check, because a new install has no profile yet.
  if (p === '/api/engine' && m === 'GET') return send(res, 200, opts.engine ? opts.engine.status() : { ready: true, running: false, failed: false, steps: [] });
  if (p === '/api/engine/start' && m === 'POST') { if (!opts.engine) throw new HttpError(404, 'engine setup is not used in this build'); return send(res, 200, opts.engine.start()); }
  if (p === '/api/health') return healthApi(req, res, url);
  if (p === '/api/profile' || p.startsWith('/api/profiles') || p === '/api/profile/mode' || p.startsWith('/api/model/')) return profileApi(req, res, url);
  if (!PROFILE && !p.startsWith('/api/prompts')) throw new HttpError(409, 'no profile yet: finish setup first');
  if (p === '/api/phrases' && m === 'POST') {   // add whole practice sentences (one per line) to this profile's Train queue
    const b = await readJson(req); if (!Array.isArray(b.add)) throw new HttpError(400, 'add must be a list of sentences');
    const norm = (x) => x.toLowerCase().replace(/[^a-z0-9 ]/g, '').replace(/\s+/g, ' ').trim();
    const cur = PF.readPhrases(PROFILE), have = new Set(cur.map(norm)), add = []; let skipped = 0;
    for (const raw of b.add.slice(0, 500)) {
      const t = String(raw ?? '').replace(/[\x00-\x1f#]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 160), n = t.split(' ').length;
      if (!t || n < 3 || n > 20 || have.has(norm(t))) { skipped++; continue; }
      if (cur.length + add.length >= 600) { skipped++; continue; }
      have.add(norm(t)); add.push(t);
    }
    if (add.length) PF.writeAtomic(PROFILE.phrases, '# Generated from your answers. Edit freely; one phrase per line.\n' + cur.concat(add).join('\n') + '\n');
    return send(res, 200, { added: add.length, skipped, total: cur.length + add.length });
  }
  if (p === '/api/words') return wordsApi(req, res);
  if (p === '/api/live' || p.startsWith('/api/live/')) return liveApi(req, res, url);
  if (p.startsWith('/api/inbox/')) return inboxApi(req, res, url);
  if (p === '/api/prompts' && m === 'GET') return send(res, 200, await loadPrompts());
  if (p === '/api/takes' && m === 'GET') {
    const out = [];
    for (const [id, e] of index) { try { out.push(await readMeta(paths(id, e.tag, e.date).json)); } catch {} }
    out.sort((a, b) => (b.created_at || '').localeCompare(a.created_at || '') || (b.id > a.id ? 1 : -1));
    const pg = page(url);
    return send(res, 200, pg.limit ? out.slice(pg.offset, pg.offset + pg.limit) : out, { 'X-Total-Count': String(out.length) });
  }
  if (p === '/api/takes/summary' && m === 'GET') {
    const sum = { count: 0, minutes: { spoken: 0, silent: 0, local: 0, cloud: 0 }, by_set: {} };
    for (const [id, e] of index) {
      let t; try { t = await readMeta(paths(id, e.tag, e.date).json); } catch { continue; }
      if (t.status !== 'done') continue;
      const mn = (t.duration_s || 0) / 60; sum.count++;
      sum.minutes[String(t.type).startsWith('spoken') ? 'spoken' : 'silent'] += mn; sum.minutes[t.tag === 'cloud-safe' ? 'cloud' : 'local'] += mn;
      if (t.prompt_set) sum.by_set[t.prompt_set] = (sum.by_set[t.prompt_set] || 0) + mn;
    }
    return send(res, 200, sum);
  }
  if (p === '/api/review/clips' && m === 'GET') {
    const tag = url.searchParams.get('tag') || '', type = url.searchParams.get('type') || '', nr = url.searchParams.get('needs_review');
    if (tag && !TAGS.has(tag)) throw new HttpError(400, 'bad tag');
    if (type && !TYPES.has(type)) throw new HttpError(400, 'bad type');
    let clips = [];
    for (const tg of tag ? [tag] : TAGS) clips.push(...await readManifest(tg));
    if (type) clips = clips.filter(c => c.take_type === type);
    if (nr === '1' || nr === 'true') clips = clips.filter(c => c.needs_review);
    const rank = (c) => (c.needs_review && !c.approved ? 0 : 1);
    clips.sort((a, b) => rank(a) - rank(b) || (a.clip_id < b.clip_id ? -1 : 1));
    let audit = {}; try { audit = JSON.parse(await fsp.readFile(path.join(PROFILE.dir, 'audit.json'), 'utf8')).clips || {}; } catch {}
    for (const c of clips) { const a = audit[c.clip_id]; if (a) { c.audit = a; if (a.flag) { c.needs_review = true; c.audit_flag = true; } } }
    const counts = { approved: clips.filter(c => c.approved).length, total: clips.length, flagged: clips.filter(c => c.audit_flag).length }, pg = page(url);
    return send(res, 200, { clips: pg.limit ? clips.slice(pg.offset, pg.offset + pg.limit) : clips, counts });
  }
  const rc = /^\/api\/review\/clip\/([^/]+)$/.exec(p);
  if (rc && m === 'POST') {
    const id = rc[1]; const { tag } = await findClip(id); const body = await readJson(req);
    if (body.text !== undefined && (typeof body.text !== 'string' || body.text.length > 5000)) throw new HttpError(400, 'bad text');
    for (const k of ['approved', 'excluded']) if (body[k] !== undefined && typeof body[k] !== 'boolean') throw new HttpError(400, 'bad ' + k);
    const next = await queue('manifest:' + tag, async () => {
      const rows = await readManifest(tag); const i = rows.findIndex(r => r.clip_id === id);
      if (i < 0) throw new HttpError(404, 'clip not found');
      for (const k of ['text', 'approved', 'excluded']) if (body[k] !== undefined) rows[i][k] = k === 'text' ? body[k].trim() : body[k];
      const tmp = manifestFile(tag) + '.tmp';
      await fsp.writeFile(tmp, rows.map(r => JSON.stringify(r)).join('\n') + '\n'); await fsp.rename(tmp, manifestFile(tag));
      return rows[i];
    });
    return send(res, 200, next);
  }
  const tr = /^\/api\/trash\/([^/]+)\/restore$/.exec(p);
  if (tr && m === 'POST') {
    const id = tr[1]; if (!ID_RE.test(id)) throw new HttpError(400, 'invalid id');
    const wj = path.join(TRASH, id + '.json'), ww = path.join(TRASH, id + '.webm');
    let meta; try { meta = await readMeta(wj); } catch { throw new HttpError(404, 'not in trash'); }
    if (!TAGS.has(meta.tag) || index.has(id)) throw new HttpError(409, 'cannot restore');
    const d = `${id.slice(2, 6)}-${id.slice(6, 8)}-${id.slice(8, 10)}`, f = paths(id, meta.tag, d);
    await fsp.mkdir(f.dir, { recursive: true }); await fsp.rename(ww, f.webm); await fsp.rename(wj, f.json);
    index.set(id, { tag: meta.tag, date: d });
    return send(res, 200, meta);
  }
  if (p === '/api/take/start' && m === 'POST') {
    const meta = await readJson(req);
    if (!TAGS.has(meta.tag)) throw new HttpError(400, 'tag must be local-only or cloud-safe');
    const { id, date } = newId();
    const f = paths(id, meta.tag, date);
    await fsp.mkdir(f.dir, { recursive: true });
    await fsp.writeFile(f.webm, '');
    await writeMeta(f.json, { ...meta, id, tag: meta.tag, created_at: new Date().toISOString(), status: 'recording' });
    index.set(id, { tag: meta.tag, date });
    return send(res, 200, { id });
  }
  const t = /^\/api\/take\/([^/]+)(?:\/(chunk|finish|retag))?$/.exec(p);
  if (t) {
    const [, id, action] = t;
    if (action === 'chunk' && m === 'POST') {
      entry(id);
      const body = await readBody(req, 256 << 20);
      const bytes = await queue(id, async () => { const e = entry(id); await fsp.appendFile(e.webm, body); return (await fsp.stat(e.webm)).size; });
      return send(res, 200, { bytes });
    }
    if (action === 'finish' && m === 'POST') {
      entry(id); const patch = await readJson(req);
      const meta = await queue(id, async () => {
        const e = entry(id); const cur = await readMeta(e.json);
        for (const k of PROTECTED) delete patch[k];
        const next = { ...cur, ...patch, status: 'done', size_bytes: (await fsp.stat(e.webm)).size };
        await writeMeta(e.json, next); return next;
      });
      return send(res, 200, meta);
    }
    if (action === 'retag' && m === 'POST') {
      entry(id); const { tag } = await readJson(req);
      if (!TAGS.has(tag)) throw new HttpError(400, 'tag must be local-only or cloud-safe');
      const meta = await queue(id, async () => {
        const e = entry(id); const cur = await readMeta(e.json);
        if (e.tag !== tag) {
          const n = paths(id, tag, e.date); await fsp.mkdir(n.dir, { recursive: true });
          await fsp.rename(e.webm, n.webm); await fsp.rename(e.json, n.json);
          index.set(id, { tag, date: e.date });
          await fsp.rmdir(e.dir).catch(() => {});
        }
        const next = { ...cur, tag }; await writeMeta(paths(id, tag, e.date).json, next); return next;
      });
      return send(res, 200, meta);
    }
    if (!action && m === 'DELETE') {
      entry(id);
      await queue(id, async () => {
        const e = entry(id); await fsp.mkdir(TRASH, { recursive: true });
        await fsp.rename(e.webm, path.join(TRASH, id + '.webm')); await fsp.rename(e.json, path.join(TRASH, id + '.json'));
        index.delete(id); await fsp.rmdir(e.dir).catch(() => {});
      });
      return send(res, 200, { ok: true, id });
    }
    throw new HttpError(405, 'method not allowed');
  }
  throw new HttpError(404, 'unknown API route');
}

const server = http.createServer(async (req, res) => {
  const t0 = Date.now();
  res.on('finish', () => console.log(`${new Date().toISOString()} ${req.method} ${req.url} ${res.statusCode} ${Date.now() - t0}ms`));
  try {
    if (!okHost((req.headers.host || '').toLowerCase())) throw new HttpError(403, 'bad host');
    const o = req.headers.origin;
    if (req.method !== 'GET' && o !== undefined && !okOrigin(o)) throw new HttpError(403, 'bad origin');
    const url = new URL(req.url, `http://${HOST}:${PORT}`);
    if (url.pathname.startsWith('/media/') && (req.method === 'GET' || req.method === 'HEAD')) return await serveMedia(req, res, url.pathname.slice(7));
    if (url.pathname.startsWith('/clip/') && (req.method === 'GET' || req.method === 'HEAD')) {
      const { tag, clip } = await findClip(url.pathname.slice(6));
      return await serveFile(req, res, path.join(DATASET, tag, 'clips', clip.clip_id + '.mp4'), 'video/mp4');
    }
    if (url.pathname.startsWith('/api/')) {
      // Uploads and recording chunks are bounded by the socket idle timeout; everything else must answer within 2 minutes.
      if (/^\/api\/(inbox\/upload|take\/[^/]+\/chunk)$/.test(url.pathname)) return await api(req, res, url);
      let to; const guard = new Promise((_, rej) => { to = setTimeout(() => rej(new HttpError(504, 'the app took too long to answer; try again')), 120000); });
      try { return await Promise.race([api(req, res, url), guard]); } finally { clearTimeout(to); }
    }
    if (req.method === 'GET' || req.method === 'HEAD') return await serveStatic(req, res, url.pathname);
    throw new HttpError(405, 'method not allowed');
  } catch (err) {
    let status = err.status || 500, msg = err.message || 'error';
    if (status === 500) { console.error(err); if (FS_MSG[err.code]) msg = FS_MSG[err.code] + ' (' + err.code + ')'; else msg = 'Unexpected problem: ' + String(msg).slice(0, 200); }
    if (res.headersSent) return res.destroy();
    send(res, status, { error: msg });
  }
});

function killJobs() { try { killTree(job.child); killTree(mjob.child); } catch {} }
process.on('exit', killJobs); // last chance: never leave python/ffmpeg children running after the app quits
server.headersTimeout = 20000; server.requestTimeout = 0; server.setTimeout(180000); // idle sockets are dropped; big uploads stay alive while bytes flow
server.on('clientError', (e, sock) => { try { if (sock.writable) sock.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n'); else sock.destroy(); } catch {} });
export async function startServer(o = {}) {
  opts = o;
  const slug = PF.activeSlug();
  if (slug) { applyProfile(slug); await fsp.mkdir(TRASH, { recursive: true }); await fsp.mkdir(TRANSCRIPTS, { recursive: true }); await scan(); }
  const listen = (p) => new Promise((res, rej) => { const f = (e) => rej(e); server.once('error', f); server.listen(p, HOST, () => { server.off('error', f); res(); }); });
  try { await listen(o.port ?? 5173); }
  catch (e) { if (e.code !== 'EADDRINUSE') throw e; console.log('port busy, using a free port'); await listen(0); }
  PORT = server.address().port;
  const url = `http://${HOST}:${PORT}`;
  console.log(`Recorder on ${url} (${index.size} takes indexed, profile ${PROFILE ? PROFILE.slug : 'none yet'})`);
  return { port: PORT, url, close: () => new Promise((res) => { killJobs(); server.close(() => res()); server.closeAllConnections?.(); }) };
}
let running = null;
export async function start(o = {}) { running = await startServer(o); return running.port; }
export const stop = () => (running ? running.close() : Promise.resolve());
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const srv = await startServer(process.env.LIP_PORT !== undefined ? { port: Number(process.env.LIP_PORT) } : {}); // LIP_PORT=0: any free port (self-check)
  const bye = () => srv.close().then(() => process.exit(0)); process.on('SIGINT', bye); process.on('SIGTERM', bye);
}
