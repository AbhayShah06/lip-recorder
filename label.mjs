#!/usr/bin/env node
// Labeling pipeline: takes -> remux -> (whisper) -> clips + dataset/<tag>/manifest.jsonl. All local.
// Batch rules: one bad take never stops the run (reason goes to dataset/<tag>/label-errors.jsonl); every clip is verified before
// it is kept; the manifest is replaced atomically; a lock file keeps two runs from interleaving; a crash leaves nothing half-written
// in place (clips are built as *.tmp.mp4 and only renamed into place after all of a take's clips verify).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
import { ffmpegPath } from './paths.mjs';
const RES = path.join(ROOT, 'resources', 'bin');
const FFMPEG = ffmpegPath(ROOT);
const FFPROBE = (() => { const p = path.join(path.dirname(FFMPEG), 'ffprobe.exe'); return fs.existsSync(p) ? p : null; })();
const WHISPER_GPU = process.env.WHISPER_CLI || path.join(RES, 'whisper-gpu', 'whisper-cli.exe');
const WHISPER_CPU = path.join(RES, 'whisper', 'whisper-cli.exe');
const MODELS = process.env.WHISPER_MODELS || path.join(RES, 'whisper-models');
const BASE = process.env.LIP_PROFILE_DIR || ROOT; // per-profile folder; unset = original layout
const WORK = path.join(BASE, 'work'), DATA = path.join(BASE, 'data'), DATASET = path.join(BASE, 'dataset');
const PAD = 0.3, MIN_CLIP = 1.5, MAX_CLIP = 10, PAUSE = 0.6, CONF_MIN = 0.80, DUR_TOL = 0.3, FAIL_RATIO = 0.2;
const LOCK = path.join(DATASET, '.label.lock');

const args = process.argv.slice(2);
const opt = (f, d) => { const i = args.indexOf(f); return i >= 0 && args[i + 1] ? args[i + 1] : d; };
const tagArg = opt('--tag', 'both'), takeArg = opt('--take', null), force = args.includes('--force'), asJson = args.includes('--json');
if (!['both', 'local-only', 'cloud-safe'].includes(tagArg)) { console.error('--tag must be local-only, cloud-safe or both'); process.exit(1); }
if (takeArg && !/^t-\d{8}-\d{6}-\d{3}$/.test(takeArg)) { console.error('invalid --take id'); process.exit(1); }

const tailStr = (s, n = 300) => String(s || '').trim().replace(/\s+/g, ' ').slice(-n);
class StageError extends Error { constructor(stage, msg) { super(msg); this.stage = stage; } }

/* ---------- process helpers: capture exit code + stderr, time out, never throw ---------- */
function run(bin, a, timeoutMs = 10 * 60 * 1000) {
  return spawnSync(bin, a, { encoding: 'utf8', windowsHide: true, maxBuffer: 1 << 28, timeout: timeoutMs, killSignal: 'SIGKILL' });
}
function why(r, name) {
  if (r.error) {
    if (r.error.code === 'ETIMEDOUT') return `${name} timed out`;
    if (r.error.code === 'ENOENT') return `${name} not found`;
    if (r.error.code === 'EACCES' || r.error.code === 'EPERM') return `${name} was blocked by Windows (permissions or antivirus)`;
    if (r.error.code === 'EBUSY') return `${name} is in use by another program`;
    return `${name} could not start: ${r.error.message}`;
  }
  if (r.signal) return `${name} was killed (${r.signal})`;
  return `${name} exit ${r.status}: ${tailStr(r.stderr)}`;
}
// Run ffmpeg. Returns null on success, else a one-line reason.
function ff(a, timeoutMs) { const r = run(FFMPEG, ['-hide_banner', '-loglevel', 'error', '-y', ...a], timeoutMs); return r.status === 0 && !r.error ? null : why(r, 'ffmpeg'); }
// Inspect a media file: { opened, video, audio, duration|null }
function info(file) {
  if (FFPROBE) {
    const r = run(FFPROBE, ['-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', file], 60000);
    try { const j = JSON.parse(r.stdout), st = j.streams || [], d = parseFloat(j.format && j.format.duration); return { opened: true, video: st.some(s => s.codec_type === 'video'), audio: st.some(s => s.codec_type === 'audio'), duration: Number.isFinite(d) ? d : null }; } catch { return { opened: false, error: why(r, 'ffprobe') }; }
  }
  const r = run(FFMPEG, ['-hide_banner', '-i', file], 60000), t = r.stderr || '';
  const d = /Duration: (\d+):(\d+):(\d+(?:\.\d+)?)/.exec(t);
  return { opened: /Input #0/.test(t), video: /Stream #\d+:\d+[^\n]*: Video:/.test(t), audio: /Stream #\d+:\d+[^\n]*: Audio:/.test(t), duration: d ? +d[1] * 3600 + +d[2] * 60 + +d[3] : null, error: r.error ? why(r, 'ffmpeg') : tailStr(t, 160) };
}
// Fallback when the container has no duration: decode to nowhere and read the last progress time.
function decodeDuration(file) {
  const r = run(FFMPEG, ['-hide_banner', '-nostats', '-i', file, '-an', '-f', 'null', '-'], 30 * 60 * 1000), t = r.stderr || '';
  const all = [...t.matchAll(/time=(\d+):(\d+):(\d+(?:\.\d+)?)/g)]; const m = all[all.length - 1];
  return m ? +m[1] * 3600 + +m[2] * 60 + +m[3] : 0;
}
const timeoutFor = (bytes) => Math.round(Math.min(30 * 60 * 1000, 120000 + (bytes / 1048576) * 2000));

if (!fs.existsSync(FFMPEG)) { console.error(`Missing ffmpeg: ${FFMPEG}. Reinstall the app or set the FFMPEG environment variable to ffmpeg.exe.`); process.exit(2); }
{ const r = run(FFMPEG, ['-hide_banner', '-version'], 20000); if (r.status !== 0) { console.error('ffmpeg is present but will not run: ' + why(r, 'ffmpeg')); process.exit(2); } }

/* ---------- whisper (optional: spoken takes fall back to "needs review" without it) ---------- */
let whisperModel = null, whisperDown = '';
function findModel() {
  if (whisperModel) return whisperModel;
  const want = process.env.WHISPER_MODEL || path.join(MODELS, 'ggml-large-v3-turbo.bin');
  if (fs.existsSync(want)) return (whisperModel = want);
  const alt = fs.existsSync(MODELS) ? fs.readdirSync(MODELS).find(f => /^ggml-.*\.bin$/.test(f)) : null;
  if (alt) return (whisperModel = path.join(MODELS, alt));
  throw new StageError('whisper-permanent', `Whisper model missing: ${want} (no other ggml-*.bin in ${MODELS}; set WHISPER_MODEL)`);
}
const nonAscii = (p) => /[^\x20-\x7e]/.test(p);
function transcribe(wav, id) {
  const model = findModel();
  const bins = [WHISPER_GPU, WHISPER_CPU].filter(b => fs.existsSync(b));
  if (!bins.length) throw new StageError('whisper-permanent', `whisper-cli not found (looked for ${WHISPER_GPU} and ${WHISPER_CPU}; set WHISPER_CLI)`);
  // whisper-cli cannot always open non-ASCII paths on Windows: work in a plain temp folder in that case.
  let dir = WORK, tmpDir = null;
  if (nonAscii(WORK) || nonAscii(model)) { const t = os.tmpdir(); if (!nonAscii(t)) { tmpDir = fs.mkdtempSync(path.join(t, 'lip-label-')); dir = tmpDir; } }
  const w = dir === WORK ? wav : path.join(dir, id + '.wav'), prefix = path.join(dir, id);
  try {
    if (dir !== WORK) fs.copyFileSync(wav, w);
    fs.rmSync(prefix + '.json', { force: true });
    const a = ['-m', model, '-f', w, '-ojf', '-of', prefix, '-l', 'en', '-np'], notes = [];
    for (const bin of bins) {
      const r = run(bin, a, timeoutFor(fs.statSync(w).size) * 2);
      if (r.status === 0 && !r.error && fs.existsSync(prefix + '.json')) {
        try { return JSON.parse(fs.readFileSync(prefix + '.json', 'utf8').replace(/^\uFEFF/, '')); } catch (e) { notes.push(`${path.basename(bin)}: unreadable output (${e.message})`); continue; }
      }
      notes.push(`${path.basename(bin)}: ${why(r, 'whisper-cli')}`);
      console.log(`  whisper failed with ${bin} (${r.status ?? r.error?.code}); ${bin === bins[bins.length - 1] ? 'giving up' : 'trying the next build'}`);
    }
    throw new StageError('whisper', 'whisper-cli failed: ' + notes.join(' | '));
  } finally { if (tmpDir) fs.rmSync(tmpDir, { recursive: true, force: true }); }
}

// Build words {t,s,e,p} from whisper full-JSON tokens (a token starting with a space begins a new word).
function words(j) {
  const out = [];
  for (const seg of j.transcription || []) {
    for (const tk of seg.tokens || []) {
      const txt = tk.text ?? '';
      if (!txt || /^\[_.*\]$/.test(txt) || /^<\|.*\|>$/.test(txt)) continue;
      const s = (tk.offsets?.from ?? 0) / 1000, e = (tk.offsets?.to ?? 0) / 1000, p = typeof tk.p === 'number' ? tk.p : 1;
      const w = out[out.length - 1];
      if (w && !/^\s/.test(txt)) { w.t += txt; w.e = Math.max(w.e, e); w.ps.push(p); }
      else out.push({ t: txt.trim(), s, e: Math.max(e, s), ps: [p] });
    }
  }
  for (const w of out) w.p = w.ps.reduce((a, b) => a + b, 0) / w.ps.length;
  return out.filter(w => w.t);
}

function splitLong(ws) {
  if (ws.length < 2 || ws[ws.length - 1].e - ws[0].s <= MAX_CLIP) return [ws];
  let best = 1, bg = -Infinity;
  for (let i = 1; i < ws.length; i++) {
    const score = (ws[i].s - ws[i - 1].e) - Math.abs(i / ws.length - 0.5) * 0.2;
    if (score > bg) { bg = score; best = i; }
  }
  return [...splitLong(ws.slice(0, best)), ...splitLong(ws.slice(best))];
}

function segmentClips(ws) {
  const sentences = []; let cur = [];
  ws.forEach((w, i) => {
    cur.push(w);
    const next = ws[i + 1];
    if (!next || /[.?!]$/.test(w.t) || next.s - w.e > PAUSE) { sentences.push(cur); cur = []; }
  });
  const pieces = sentences.flatMap(splitLong);
  const dur = p => p[p.length - 1].e - p[0].s;
  const gapTo = (a, b) => b[0].s - a[a.length - 1].e;
  for (;;) {
    let done = true;
    for (let i = 0; i < pieces.length; i++) {
      if (dur(pieces[i]) >= MIN_CLIP) continue;
      const prevOk = i > 0 && dur([...pieces[i - 1], ...pieces[i]]) <= MAX_CLIP;
      const nextOk = i < pieces.length - 1 && dur([...pieces[i], ...pieces[i + 1]]) <= MAX_CLIP;
      if (!prevOk && !nextOk) continue;
      const usePrev = prevOk && (!nextOk || gapTo(pieces[i - 1], pieces[i]) <= gapTo(pieces[i], pieces[i + 1]));
      if (usePrev) pieces.splice(i - 1, 2, [...pieces[i - 1], ...pieces[i]]);
      else pieces.splice(i, 2, [...pieces[i], ...pieces[i + 1]]);
      done = false; break;
    }
    if (done) break;
  }
  return pieces;
}

const splitOf = (id) => { const n = crypto.createHash('sha1').update(id).digest().readUInt32BE(0) % 100; return n < 80 ? 'train' : n < 90 ? 'val' : 'test'; };
const r3 = (x) => Math.round(x * 1000) / 1000;

function cut(src, out, start, dur, timeoutMs) {
  const a = [];
  if (start != null) a.push('-ss', String(start), '-t', String(dur));
  a.push('-i', src, '-an', '-vf', 'fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-f', 'mp4', out);
  return ff(a, timeoutMs);
}
// A clip is only kept if it has video, size > 0 and a length within DUR_TOL of what we asked for.
function verifyClip(file, expected) {
  let st; try { st = fs.statSync(file); } catch { return 'clip file was not written'; }
  if (!st.size) return 'clip file is empty';
  const i = info(file);
  if (!i.opened) return 'clip cannot be read back: ' + (i.error || 'unknown');
  if (!i.video) return 'clip has no video stream';
  if (i.duration == null) return 'clip has no readable duration';
  if (Math.abs(i.duration - expected) > DUR_TOL) return `clip is ${i.duration.toFixed(2)}s, expected ${expected.toFixed(2)}s`;
  return null;
}

/* ---------- takes ---------- */
const errors = []; // {take_id, tag, stage, reason}
function listTakes() {
  const out = [];
  for (const tag of ['local-only', 'cloud-safe']) {
    if (tagArg !== 'both' && tagArg !== tag) continue;
    const td = path.join(DATA, tag);
    let dates = []; try { dates = fs.readdirSync(td).filter(d => /^\d{4}-\d{2}-\d{2}$/.test(d)); } catch { continue; }
    for (const date of dates) {
      let files = []; try { files = fs.readdirSync(path.join(td, date)); } catch (e) { errors.push({ take_id: `${tag}/${date}`, tag, stage: 'scan', reason: 'cannot read folder: ' + e.code }); continue; }
      for (const f of files) {
        const m = /^(t-\d{8}-\d{6}-\d{3})\.json$/.exec(f);
        if (!m || (takeArg && m[1] !== takeArg)) continue;
        const webm = path.join(td, date, m[1] + '.webm');
        let meta;
        try { meta = JSON.parse(fs.readFileSync(path.join(td, date, f), 'utf8').replace(/^\uFEFF/, '')); if (!meta || typeof meta !== 'object') throw new Error('not an object'); }
        catch (e) { out.push({ id: m[1], tag, bad: 'details file unreadable: ' + e.message }); continue; }
        if (meta.status !== 'done') continue; // still recording or abandoned: not ours to touch
        out.push({ id: m[1], tag, meta, webm, bad: fs.existsSync(webm) ? '' : 'video file is missing' });
      }
    }
  }
  return out.sort((a, b) => a.id.localeCompare(b.id));
}

const manifestPath = (tag) => path.join(DATASET, tag, 'manifest.jsonl');
// Tolerant read: lines that do not parse are kept verbatim (never dropped by a rewrite) and reported.
function readManifest(tag) {
  const rows = [], badLines = [];
  let text = ''; try { text = fs.readFileSync(manifestPath(tag), 'utf8'); } catch (e) { if (e.code !== 'ENOENT') throw new Error(`cannot read ${manifestPath(tag)}: ${e.code}`); }
  for (const l of text.split(/\r?\n/)) { if (!l.trim()) continue; try { const r = JSON.parse(l); if (r && typeof r === 'object' && !Array.isArray(r)) rows.push(r); else badLines.push(l); } catch { badLines.push(l); } }
  return { rows, badLines };
}
function renameRetry(a, b) {
  for (let i = 0; ; i++) { try { fs.renameSync(a, b); return; } catch (e) { if (i >= 4 || !['EBUSY', 'EPERM', 'EACCES'].includes(e.code)) throw e; Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 150 * (i + 1)); } }
}
function writeManifest(tag, rows, badLines = []) {
  fs.mkdirSync(path.dirname(manifestPath(tag)), { recursive: true });
  const tmp = manifestPath(tag) + '.' + process.pid + '.tmp', lines = [...rows.map(r => JSON.stringify(r)), ...badLines];
  try { fs.writeFileSync(tmp, lines.join('\n') + (lines.length ? '\n' : '')); renameRetry(tmp, manifestPath(tag)); }
  catch (e) { try { fs.rmSync(tmp, { force: true }); } catch {} throw new StageError('manifest', 'could not save the clip list: ' + (e.code || e.message)); }
}
function logError(e) {
  try { fs.mkdirSync(path.join(DATASET, e.tag), { recursive: true }); fs.appendFileSync(path.join(DATASET, e.tag, 'label-errors.jsonl'), JSON.stringify({ ts: new Date().toISOString(), ...e }) + '\n'); } catch { /* logging must never fail the run */ }
}

/* ---------- lock ---------- */
let locked = false;
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
function acquireLock() {
  fs.mkdirSync(DATASET, { recursive: true });
  for (let i = 0; i < 3; i++) {
    try { const fd = fs.openSync(LOCK, 'wx'); fs.writeSync(fd, JSON.stringify({ pid: process.pid, started: Date.now() })); fs.closeSync(fd); locked = true; return null; }
    catch (e) {
      if (e.code !== 'EEXIST') throw e;
      let o = {}; try { o = JSON.parse(fs.readFileSync(LOCK, 'utf8')); } catch {}
      const stale = !o.pid || !alive(o.pid) || Date.now() - (o.started || 0) > 6 * 3600 * 1000;
      if (!stale) return o;
      try { fs.rmSync(LOCK, { force: true }); } catch {}
    }
  }
  return {};
}
const release = () => { if (locked) { locked = false; try { fs.rmSync(LOCK, { force: true }); } catch {} } };
process.on('exit', release);
for (const s of ['SIGINT', 'SIGTERM', 'SIGBREAK']) process.on(s, () => { console.log('\nInterrupted. Nothing half-written was kept; run again to continue.'); process.exit(130); });

const held = acquireLock();
if (held) { console.error(`Another labeling run is in progress (process ${held.pid ?? 'unknown'}). Wait for it to finish; if it crashed, delete ${LOCK}.`); process.exit(3); }

/* ---------- one take ---------- */
function processTake(t) {
  const { id, tag, meta } = t, type = meta.type;
  let text = null, source = 'script';
  if (type !== 'spoken-natural') {
    text = String(meta.prompt_text || '').trim();
    if (type === 'silent-free') source = 'user-typed';
    if (!text) return { skip: `no ${type === 'silent-free' ? 'typed text' : 'prompt_text'}` };
  }
  const st = fs.statSync(t.webm);
  if (!st.size) throw new StageError('input', 'video file is empty (0 bytes)');
  try { const f = fs.statfsSync(WORK); const free = f.bavail * f.bsize; if (free < Math.max(500e6, st.size * 3)) throw new StageError('disk', `not enough free disk space (${(free / 1e9).toFixed(1)} GB free)`); } catch (e) { if (e instanceof StageError) throw e; }
  console.log(`label ${id} (${type}, ${tag})`);
  const tmo = timeoutFor(st.size);
  const mkv = path.join(WORK, id + '.mkv'), tmpMkv = path.join(WORK, id + '.tmp.mkv'), wav = path.join(WORK, id + '.wav');
  fs.rmSync(tmpMkv, { force: true });
  let err = ff(['-fflags', '+genpts', '-i', t.webm, '-c', 'copy', '-f', 'matroska', tmpMkv], tmo);
  if (err) { console.log('  remux copy failed, re-encoding'); err = ff(['-i', t.webm, '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-f', 'matroska', tmpMkv], tmo); }
  if (err) { fs.rmSync(tmpMkv, { force: true }); throw new StageError('remux', 'could not read this recording (it may be damaged): ' + err); }
  renameRetry(tmpMkv, mkv);
  const mi = info(mkv);
  if (!mi.opened) throw new StageError('probe', 'recording cannot be opened: ' + (mi.error || 'unknown'));
  if (!mi.video) throw new StageError('probe', 'recording has no video stream');
  let total = mi.duration || 0;
  if (!(total > 0.05)) total = decodeDuration(mkv); // webm from the browser often has no duration header
  if (!(total > 0.1)) throw new StageError('probe', 'recording has zero length');

  const clips = []; // {start,end,text,confidence,source}
  let note = '';
  if (type === 'spoken-natural') {
    let ws = null;
    if (!mi.audio) note = 'this recording has no audio track';
    else if (whisperDown) note = whisperDown;
    else {
      const e = ff(['-i', mkv, '-vn', '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', wav], tmo);
      if (e) note = 'could not extract audio: ' + e;
      else {
        try { ws = words(transcribe(wav, id)); }
        catch (ex) {
          note = ex.message;
          if (ex.stage === 'whisper-permanent') { whisperDown = ex.message; console.log('  ' + ex.message + '\n  Spoken takes will be cut as one or more clips marked "needs review" (type the text on the Review tab).'); }
        }
      }
    }
    if (ws) {
      for (const piece of segmentClips(ws)) {
        const conf = piece.reduce((a, w) => a + w.p, 0) / piece.length;
        clips.push({ start: Math.max(0, piece[0].s - PAD), end: Math.min(total, piece[piece.length - 1].e + PAD),
          text: piece.map(w => w.t).join(' ').replace(/\s+([.,!?;:])/g, '$1'), confidence: conf, source: 'whisper' });
      }
      if (!clips.length) return { skip: 'no speech found', stage: 'whisper' };
    } else {
      console.log(`  ${note}; marking for review instead`);
      errors.push({ take_id: id, tag, stage: 'whisper', reason: note, soft: true });
      const n = Math.max(1, Math.ceil(total / MAX_CLIP)), w = total / n;
      for (let i = 0; i < n; i++) clips.push({ start: i * w, end: Math.min(total, (i + 1) * w), text: '', confidence: 0, source: 'unlabeled' });
    }
  } else clips.push({ start: 0, end: total, text, confidence: 1, source });

  // Build every clip under a temp name, verify, retry once, and only then move them all into place.
  const outDir = path.join(DATASET, tag, 'clips'); fs.mkdirSync(outDir, { recursive: true });
  for (const f of fs.readdirSync(outDir)) if (f.startsWith(id + '-') && f.endsWith('.tmp.mp4')) fs.rmSync(path.join(outDir, f), { force: true });
  const rows = [], staged = [];
  try {
    clips.forEach((c, i) => {
      const cid = `${id}-${String(i + 1).padStart(3, '0')}`, tmp = path.join(outDir, cid + '.tmp.mp4');
      const whole = type !== 'spoken-natural';
      const dur = whole ? total : r3(c.end - c.start);
      if (dur < 0.2) throw new StageError('clip', `clip ${cid} would be ${dur}s long`);
      let bad = '';
      for (let attempt = 1; attempt <= 2; attempt++) {
        fs.rmSync(tmp, { force: true });
        bad = cut(mkv, tmp, whole ? null : r3(c.start), dur, tmo) || verifyClip(tmp, dur);
        if (!bad) break;
        console.log(`  clip ${cid} attempt ${attempt} failed: ${bad}`);
      }
      if (bad) throw new StageError('clip', `clip ${cid}: ${bad}`);
      staged.push([tmp, path.join(outDir, cid + '.mp4')]);
      const needs = c.source === 'unlabeled' || (c.source === 'whisper' && (c.confidence < CONF_MIN || c.text.replace(/\W/g, '').length < 3));
      rows.push({ clip_id: cid, clip: `clips/${cid}.mp4`, take_id: id, take_type: type, tag, text: c.text, start: r3(c.start), end: r3(c.end),
        duration: r3(c.end - c.start), source: c.source, confidence: r3(c.confidence), needs_review: needs, approved: c.source === 'script' || c.source === 'user-typed' || (c.source === 'whisper' && !needs), /* known text needs no review */ split: splitOf(id) });
    });
    for (const [tmp, fin] of staged) renameRetry(tmp, fin);
  } catch (e) { for (const [tmp] of staged) fs.rmSync(tmp, { force: true }); fs.readdirSync(outDir).filter(f => f.startsWith(id + '-') && f.endsWith('.tmp.mp4')).forEach(f => fs.rmSync(path.join(outDir, f), { force: true })); throw e; }
  // Re-read just before writing so a review edit made during labeling is not lost.
  const { rows: now, badLines } = readManifest(tag);
  writeManifest(tag, [...now.filter(r => r.take_id !== id), ...rows], badLines);
  const keep = new Set(rows.map(r => r.clip_id + '.mp4')); // a forced re-run may produce fewer clips: drop the stale ones
  for (const f of fs.readdirSync(outDir)) if (f.startsWith(id + '-') && /^t-\d{8}-\d{6}-\d{3}-\d{3}\.mp4$/.test(f) && !keep.has(f)) fs.rmSync(path.join(outDir, f), { force: true });
  return { rows, type };
}

/* ---------- batch ---------- */
const stats = { takes: 0, clips: 0, review: 0, skipped: 0, failed: 0, min: {}, bad_manifest_lines: 0 };
fs.mkdirSync(WORK, { recursive: true });
for (const tag of ['local-only', 'cloud-safe']) { // leftovers of an earlier crash: only ever *.tmp.* files
  for (const d of [path.join(DATASET, tag, 'clips'), WORK]) { try { for (const f of fs.readdirSync(d)) if (/\.tmp\.(mp4|mkv)$/.test(f) && Date.now() - fs.statSync(path.join(d, f)).mtimeMs > 60000) fs.rmSync(path.join(d, f), { force: true }); } catch {} }
  try { stats.bad_manifest_lines += readManifest(tag).badLines.length; } catch (e) { console.log(e.message); }
}
if (stats.bad_manifest_lines) console.log(`warning: ${stats.bad_manifest_lines} damaged line(s) in a manifest were kept untouched (they are not used).`);

const takes = listTakes();
for (const e of errors.splice(0)) { console.log(`  FAILED ${e.take_id}: ${e.reason}`); stats.failed++; logError(e); }
for (const t of takes) {
  try {
    if (t.bad) throw new StageError('input', t.bad);
    if (!force && readManifest(t.tag).rows.some(r => r.take_id === t.id)) continue; // already done: resume skips it
    const r = processTake(t);
    if (r.skip) { console.log(`skip ${t.id}: ${r.skip}`); stats.skipped++; if (r.stage) logError({ take_id: t.id, tag: t.tag, stage: r.stage, reason: r.skip, soft: true }); continue; }
    stats.takes++; stats.clips += r.rows.length; stats.review += r.rows.filter(x => x.needs_review).length;
    stats.min[r.type] = (stats.min[r.type] || 0) + r.rows.reduce((a, x) => a + x.duration, 0) / 60;
  } catch (e) {
    const stage = e.stage || 'unexpected', reason = e.message || String(e);
    console.log(`  FAILED ${t.id} [${stage}]: ${reason}`); stats.failed++;
    logError({ take_id: t.id, tag: t.tag, stage, reason });
  }
  for (const e of errors.splice(0)) logError(e); // soft notes (e.g. whisper fallback)
}
const attempted = stats.takes + stats.failed;
const bad = stats.failed > 0 && (stats.takes === 0 || stats.failed / attempted > FAIL_RATIO);
console.log(`\nSummary: ${stats.takes} takes, ${stats.clips} clips, ${stats.review} need review, ${stats.skipped} skipped, ${stats.failed} failed`);
for (const [k, v] of Object.entries(stats.min)) console.log(`  ${k}: ${v.toFixed(2)} min`);
if (stats.failed) console.log(`  Reasons are in dataset/<tag>/label-errors.jsonl. ${bad ? 'Too many takes failed, so this run is reported as failed.' : 'The rest of the batch is fine.'}`);
if (asJson) console.log(JSON.stringify({ summary: { ...stats, ok: !bad } }));
process.exit(bad ? 1 : 0);
