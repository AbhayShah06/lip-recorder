// Shared health checks (used by server.mjs for /api/health and by tools/selfcheck.mjs). Read-only: never writes, moves or deletes.
// A check is { id, group: 'Program'|'Engine'|'Your recordings', title, status: 'ok'|'warn'|'fail', detail, fix, blocking? }.
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';

export const GROUPS = ['Program', 'Engine', 'Your recordings'];
export const TAGS = ['local-only', 'cloud-safe'];
const TAKE_JSON = /^(t-\d{8}-\d{6}-\d{3})\.json$/, TAKE_WEBM = /^(t-\d{8}-\d{6}-\d{3})\.webm$/;

export const mk = (id, group, title, status, detail = '', fix = '', extra = {}) => ({ id, group, title, status, detail, fix, ...extra });
export const worst = (checks) => (checks.some(c => c.status === 'fail') ? 'fail' : checks.some(c => c.status === 'warn') ? 'warn' : 'ok');

/* ---------- process helper: never throws, always times out ---------- */
export function sh(bin, args, { timeout = 15000, cwd, env } = {}) {
  return new Promise((resolve) => {
    let out = '', err = '', done = false, c, timer;
    const fin = (r) => { if (done) return; done = true; clearTimeout(timer); resolve({ stdout: out, stderr: err, ...r }); };
    try { c = spawn(bin, args, { windowsHide: true, cwd, env }); } catch (e) { return fin({ code: null, error: e }); }
    c.stdout.on('data', d => { if (out.length < 2e6) out += d; });
    c.stderr.on('data', d => { if (err.length < 2e6) err += d; });
    c.on('error', e => fin({ code: null, error: e }));
    c.on('close', code => fin({ code }));
    timer = setTimeout(() => { try { c.kill(); } catch {} fin({ code: null, timedOut: true }); }, timeout);
  });
}

// Turn a spawn failure into one plain sentence.
export function spawnProblem(e, what = 'the program') {
  const code = e && e.code;
  if (code === 'ENOENT') return `Could not start ${what}: the file was not found.`;
  if (code === 'EACCES' || code === 'EPERM') return `Could not start ${what}: Windows blocked it (permissions or antivirus).`;
  if (code === 'EBUSY') return `Could not start ${what}: the file is in use by another program.`;
  if (code === 'UNKNOWN') return `Could not start ${what}: Windows refused to run it (the file may be damaged).`;
  return `Could not start ${what}: ${(e && e.message) || 'unknown error'}`;
}
export const tail = (s, n = 300) => String(s || '').trim().slice(-n);

/* ---------- media probing ---------- */
export const ffprobePath = (ffmpeg) => { const p = path.join(path.dirname(ffmpeg), process.platform === 'win32' ? 'ffprobe.exe' : 'ffprobe'); return fs.existsSync(p) ? p : null; };
export function parseInfo(text) {
  const d = /Duration: (\d+):(\d+):(\d+(?:\.\d+)?)/.exec(text);
  return { opened: /Input #0/.test(text), video: /Stream #\d+:\d+[^\n]*: Video:/.test(text), audio: /Stream #\d+:\d+[^\n]*: Audio:/.test(text), duration: d ? +d[1] * 3600 + +d[2] * 60 + +d[3] : null };
}
// -> { ok, video, audio, duration|null, error }
export async function probeMedia(file, ffmpeg, timeout = 20000) {
  const fp = ffprobePath(ffmpeg);
  if (fp) {
    const r = await sh(fp, ['-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', file], { timeout });
    try {
      const j = JSON.parse(r.stdout), st = j.streams || [], dd = parseFloat(j.format && j.format.duration);
      return { ok: true, video: st.some(s => s.codec_type === 'video'), audio: st.some(s => s.codec_type === 'audio'), duration: Number.isFinite(dd) ? dd : null };
    } catch { return { ok: false, error: tail(r.stderr) || 'ffprobe could not read the file' }; }
  }
  const r = await sh(ffmpeg, ['-hide_banner', '-i', file], { timeout });
  if (r.error) return { ok: false, error: spawnProblem(r.error, 'ffmpeg') };
  if (r.timedOut) return { ok: false, error: 'probe timed out' };
  const i = parseInfo(r.stderr);
  if (!i.opened) return { ok: false, error: tail(r.stderr, 160) || 'unreadable file' };
  return { ok: true, video: i.video, audio: i.audio, duration: i.duration };
}

/* ---------- small helpers ---------- */
const readJsonFile = async (f) => JSON.parse((await fsp.readFile(f, 'utf8')).replace(/^﻿/, ''));
const list = (arr, n = 4) => arr.slice(0, n).join(', ') + (arr.length > n ? ` and ${arr.length - n} more` : '');
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
const BADTEXT = /[\u0000-\u0008\u000b\u000c\u000e-\u001f�]|Ã[\u0080-¿]|â\u0080/;
async function mapLimit(items, n, fn) {
  const out = new Array(items.length); let i = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => { while (i < items.length) { const k = i++; out[k] = await fn(items[k], k); } }));
  return out;
}

/* ---------- Program + Engine ---------- */
export async function programChecks({ root, ffmpeg, py, dataDir, profile }) {
  const C = [];
  const need = ['server.mjs', 'paths.mjs', 'label.mjs', path.join('public', 'index.html'), path.join('public', 'train.html'), path.join('public', 'model.html')];
  const bad = need.filter(f => { try { return fs.statSync(path.join(root, f)).size === 0; } catch { return true; } });
  C.push(bad.length ? mk('prog.files', 'Program', 'Program files', 'fail', `Missing or empty: ${bad.join(', ')}.`, 'Reinstall Lip Recorder. Your recordings are kept when you reinstall.', { blocking: true })
    : mk('prog.files', 'Program', 'Program files', 'ok', 'All core files are present.'));

  let ff = null;
  if (!ffmpeg || !fs.existsSync(ffmpeg)) C.push(mk('prog.ffmpeg', 'Program', 'Video tool (ffmpeg)', 'fail', `ffmpeg was not found at ${ffmpeg || '(no path)'}.`, 'Reinstall Lip Recorder, or set the FFMPEG environment variable to the full path of ffmpeg.exe. Recording still works; cutting clips does not.', { blocking: true }));
  else {
    const r = await sh(ffmpeg, ['-hide_banner', '-version'], { timeout: 15000 });
    if (r.error) C.push(mk('prog.ffmpeg', 'Program', 'Video tool (ffmpeg)', 'fail', spawnProblem(r.error, 'ffmpeg'), 'Reinstall Lip Recorder. If it keeps failing, your antivirus may be blocking ffmpeg.exe.', { blocking: true }));
    else if (r.code !== 0) C.push(mk('prog.ffmpeg', 'Program', 'Video tool (ffmpeg)', 'fail', `ffmpeg exited with code ${r.code}. ${tail(r.stderr, 160)}`, 'The file may be damaged. Reinstall Lip Recorder.', { blocking: true }));
    else { ff = (/ffmpeg version (\S+)/.exec(r.stdout) || [])[1] || 'unknown'; C.push(mk('prog.ffmpeg', 'Program', 'Video tool (ffmpeg)', 'ok', `ffmpeg ${ff} runs. ${ffprobePath(ffmpeg) ? 'ffprobe found.' : 'ffprobe not present; ffmpeg is used to inspect files.'}`)); }
  }
  if (ff) {
    const r = await sh(ffmpeg, ['-hide_banner', '-encoders'], { timeout: 15000 });
    C.push(/\blibx264\b/.test(r.stdout) ? mk('prog.h264', 'Program', 'H.264 video encoder', 'ok', 'libx264 is available.')
      : mk('prog.h264', 'Program', 'H.264 video encoder', 'fail', 'This ffmpeg cannot write H.264 video, which clips need.', 'Use the ffmpeg that ships with Lip Recorder (reinstall), or point FFMPEG at a full build.', { blocking: true }));
  }

  try {
    const s = fs.statfsSync(dataDir || root), gb = (s.bavail * s.bsize) / 1e9;
    C.push(gb < 1 ? mk('prog.disk', 'Program', 'Free disk space', 'fail', `Only ${gb.toFixed(1)} GB free on the drive holding your recordings.`, 'Free some space now: recordings may fail to save. Recording uses about 0.5 GB per 10 minutes.', { blocking: true })
      : gb < 5 ? mk('prog.disk', 'Program', 'Free disk space', 'warn', `${gb.toFixed(1)} GB free on the drive holding your recordings.`, 'Free some space soon. Recording uses about 0.5 GB per 10 minutes and building a model needs several GB.')
        : mk('prog.disk', 'Program', 'Free disk space', 'ok', `${gb.toFixed(0)} GB free.`));
  } catch (e) { C.push(mk('prog.disk', 'Program', 'Free disk space', 'warn', 'Could not read free space: ' + e.message, '')); }

  // prompts: non-empty and ASCII
  try {
    const dir = path.join(root, 'prompts'), files = (await fsp.readdir(dir)).filter(f => f.endsWith('.txt')), probs = [];
    for (const f of files) {
      const t = await fsp.readFile(path.join(dir, f), 'utf8'), lines = t.split(/\r?\n/).filter(l => l.trim() && !l.trim().startsWith('#'));
      if (!lines.length) probs.push(`${f} is empty`); else if (/[^\x09\x0a\x0d\x20-\x7e]/.test(t)) probs.push(`${f} has non-ASCII characters`);
    }
    C.push(!files.length ? mk('prog.prompts', 'Program', 'Practice phrases', 'fail', 'No phrase lists found in the prompts folder.', 'Reinstall Lip Recorder.', {})
      : probs.length ? mk('prog.prompts', 'Program', 'Practice phrases', 'warn', probs.join('; ') + '.', 'Open the file and remove odd characters or add phrases (one per line).')
        : mk('prog.prompts', 'Program', 'Practice phrases', 'ok', `${plural(files.length, 'phrase list')} look fine.`));
  } catch (e) { C.push(mk('prog.prompts', 'Program', 'Practice phrases', 'fail', 'Could not read the prompts folder: ' + e.message, 'Reinstall Lip Recorder.')); }

  // Engine
  if (!py || !fs.existsSync(py)) C.push(mk('eng.python', 'Engine', 'Python engine', 'warn', 'The Python engine is not installed on this PC.', 'Recording and phrases work without it. To build a model or transcribe the Inbox, install the engine (see ml/README.md).', { blocking: true }));
  else {
    const r = await sh(py, ['--version'], { timeout: 15000 });
    C.push(r.error ? mk('eng.python', 'Engine', 'Python engine', 'fail', spawnProblem(r.error, 'the Python engine'), 'Reinstall the engine (see ml/README.md).', { blocking: true })
      : r.code !== 0 ? mk('eng.python', 'Engine', 'Python engine', 'fail', `Python exited with code ${r.code}. ${tail(r.stderr, 160)}`, 'The engine folder may be damaged or moved. Recreate it (see ml/README.md).', { blocking: true })
        : mk('eng.python', 'Engine', 'Python engine', 'ok', (r.stdout || r.stderr).trim() + ' runs.'));
  }
  return C;
}

// ml/doctor.py contract: stdout = one JSON object {ok, checks:[{id,title,status,detail,fix}], elapsed}
export async function doctorChecks({ root, py, profileDir, script, quick = true, timeout = 25000 }) {
  const sc = script || path.join(root, 'ml', 'doctor.py');
  if (!py || !fs.existsSync(py)) return []; // already reported by eng.python
  if (!fs.existsSync(sc)) return [mk('doctor.missing', 'Engine', 'Engine self-check', 'warn', 'The engine self-check script (ml/doctor.py) is not present.', 'Update or reinstall Lip Recorder to get deeper engine checks.')];
  const args = [sc, '--json', ...(quick ? ['--quick'] : []), ...(profileDir ? ['--profile-dir', profileDir] : [])];
  const r = await sh(py, args, { timeout, cwd: root, env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' } });
  const fail = (d) => [mk('doctor.error', 'Engine', 'Engine self-check', 'warn', d, 'Run it by hand to see the full error: ml\\.venv\\Scripts\\python.exe ml\\doctor.py --json --quick')];
  if (r.error) return fail(spawnProblem(r.error, 'the engine self-check'));
  if (r.timedOut) return fail(`The engine self-check did not finish within ${timeout / 1000} seconds.`);
  let o = null; const text = r.stdout.trim();
  try { o = JSON.parse(text); } catch { const l = text.split(/\r?\n/).reverse().find(x => x.trim().startsWith('{')); try { o = l && JSON.parse(l); } catch {} }
  if (!o || typeof o !== 'object' || !Array.isArray(o.checks)) return fail(`The engine self-check gave an unreadable answer (exit ${r.code}). ${tail(r.stderr || text, 200)}`);
  const norm = (s) => { s = String(s || '').toLowerCase(); return s === 'ok' || s === 'pass' ? 'ok' : s === 'fail' || s === 'error' || s === 'failed' ? 'fail' : 'warn'; };
  return o.checks.filter(c => c && typeof c === 'object').map((c, i) => mk('doctor.' + String(c.id || i).slice(0, 60), 'Engine', String(c.title || c.id || 'Engine check').slice(0, 120), norm(c.status), String(c.detail || '').slice(0, 600), String(c.fix || '').slice(0, 600), { blocking: norm(c.status) === 'fail' }));
}

/* ---------- Your recordings (read-only) ---------- */
// p = resolved profile (paths.mjs). opts: { ffmpeg, deep, stuckMs, probeLimit }
export async function dataChecks(p, { ffmpeg, deep = false, stuckMs = 15 * 60 * 1000, probeLimit = 40 } = {}) {
  const G = 'Your recordings', C = [], T = (id, title, status, detail, fix) => C.push(mk(id, G, title, status, detail, fix || ''));
  const takes = new Map(); // id -> {tag,date,json?,webm?}
  let dirErrors = [];
  for (const tag of TAGS) {
    let dates = []; try { dates = await fsp.readdir(path.join(p.data, tag)); } catch { continue; }
    for (const date of dates.filter(d => /^\d{4}-\d{2}-\d{2}$/.test(d))) {
      let files = []; try { files = await fsp.readdir(path.join(p.data, tag, date)); } catch (e) { dirErrors.push(`${tag}/${date}: ${e.code || e.message}`); continue; }
      for (const f of files) {
        const mj = TAKE_JSON.exec(f), mw = TAKE_WEBM.exec(f), id = (mj || mw || [])[1];
        if (!id) continue;
        const e = takes.get(id) || { id, tag, date }; e[mj ? 'json' : 'webm'] = path.join(p.data, tag, date, f); takes.set(id, e);
      }
    }
  }
  if (dirErrors.length) T('data.dirs', 'Recording folders', 'fail', `Could not read: ${list(dirErrors)}.`, 'Check that the folder is not locked by another program or protected by antivirus.');

  const noJson = [], noWebm = [], badJson = [], stuck = [], zero = [], sizeOff = [], badText = [], notDone = [], good = [];
  await mapLimit([...takes.values()], 8, async (t) => {
    if (!t.json) { noJson.push(t.id); return; }
    let meta; try { meta = await readJsonFile(t.json); } catch { badJson.push(t.id); return; }
    if (!meta || typeof meta !== 'object') { badJson.push(t.id); return; }
    let st = null; if (t.webm) { try { st = await fsp.stat(t.webm); } catch {} }
    if (meta.status === 'recording') {
      const mt = Math.max(st ? st.mtimeMs : 0, (await fsp.stat(t.json).catch(() => ({ mtimeMs: 0 }))).mtimeMs);
      if (Date.now() - mt > stuckMs) stuck.push(t.id); return;
    }
    if (!t.webm) { noWebm.push(t.id); return; }
    if (meta.status !== 'done') { notDone.push(`${t.id} (${meta.status})`); return; }
    if (!st || st.size === 0) { zero.push(t.id); return; }
    if (typeof meta.size_bytes === 'number' && meta.size_bytes !== st.size) sizeOff.push(t.id);
    for (const k of ['prompt_text', 'prompt_set']) if (typeof meta[k] === 'string' && BADTEXT.test(meta[k])) { badText.push(t.id); break; }
    good.push({ ...t, meta, size: st.size });
  });
  const total = takes.size;
  T('data.pairs', 'Every take has video and details', noJson.length || noWebm.length ? 'fail' : 'ok',
    noJson.length || noWebm.length ? [noJson.length ? `Video without a details file: ${list(noJson)}.` : '', noWebm.length ? `Details without a video: ${list(noWebm)}.` : ''].filter(Boolean).join(' ') : `${plural(total, 'take')} found, all complete pairs.`,
    noJson.length || noWebm.length ? 'Nothing was deleted. Keep these files: they may be recoverable. If a take is clearly broken, move its files out of the data folder yourself.' : '');
  if (badJson.length) T('data.json', 'Take details readable', 'fail', `Unreadable details file for: ${list(badJson)}.`, 'Open the .json next to the video in a text editor; it should be a single JSON object. Restore it from backups\\ if you have one.');
  else T('data.json', 'Take details readable', 'ok', 'All details files parse.');
  T('data.size', 'No empty recordings', zero.length ? 'fail' : 'ok', zero.length ? `Empty video file (0 bytes) for: ${list(zero)}.` : 'No zero-byte recordings.', zero.length ? 'These takes contain no video. Delete them from the Record tab, or leave them; they are skipped when building a model.' : '');
  if (sizeOff.length) T('data.size2', 'Recording sizes match', 'warn', `File size differs from the saved size for: ${list(sizeOff)}. The file may be cut short.`, 'Play the take on the Record tab. If it is broken, delete it there.');
  T('data.stuck', 'No unfinished recordings', stuck.length ? 'warn' : 'ok', stuck.length ? `${plural(stuck.length, 'take')} never finished saving (the app likely closed during recording): ${list(stuck)}.` : 'No leftovers from a crash.',
    stuck.length ? 'Open the Record tab and look at these takes; keep any that play. Nothing is deleted automatically.' : '');
  if (notDone.length) T('data.status', 'Take status', 'warn', `Unexpected status: ${list(notDone)}.`, 'These takes are ignored by labeling.');
  if (badText.length) T('data.text', 'Text is clean', 'warn', `Strange characters in the phrase text of: ${list(badText)}.`, 'Edit the phrase in your phrases file; use plain letters and punctuation.');
  else T('data.text', 'Text is clean', 'ok', 'Phrase text looks normal.');

  // inbox leftovers (read-only)
  try {
    const names = await fsp.readdir(p.inbox), parts = names.filter(n => n.endsWith('.part'));
    if (parts.length) T('data.inbox', 'Inbox', 'warn', `${plural(parts.length, 'upload')} did not finish (${list(parts, 3)}).`, 'Upload those videos again; the unfinished .part files can be deleted from the inbox folder.');
  } catch { /* no inbox yet */ }

  // deep: probe media
  if (deep && ffmpeg && fs.existsSync(ffmpeg) && good.length) {
    const sample = good.sort((a, b) => (a.id < b.id ? 1 : -1)).slice(0, probeLimit);
    const unread = [], noVid = [], durOff = [];
    await mapLimit(sample, 3, async (t) => {
      const r = await probeMedia(t.webm, ffmpeg);
      if (!r.ok) unread.push(t.id); else if (!r.video) noVid.push(t.id);
      else if (r.duration != null && typeof t.meta.duration_s === 'number' && t.meta.duration_s > 0 && Math.abs(r.duration - t.meta.duration_s) > Math.max(2, t.meta.duration_s * 0.3)) durOff.push(`${t.id} (${r.duration.toFixed(1)}s vs ${t.meta.duration_s}s)`);
    });
    T('data.media', 'Recordings play', unread.length || noVid.length ? 'fail' : 'ok',
      unread.length || noVid.length ? [unread.length ? `Cannot be read: ${list(unread)}.` : '', noVid.length ? `No video track: ${list(noVid)}.` : ''].filter(Boolean).join(' ') : `Checked ${plural(sample.length, 'recording')}; all have video.`,
      unread.length || noVid.length ? 'These files are damaged. They are skipped when building. Delete them from the Record tab if you do not need them.' : '');
    if (durOff.length) T('data.duration', 'Lengths match', 'warn', `Length differs from what was recorded: ${list(durOff, 3)}.`, 'The recording may have been cut short. Play it on the Record tab.');
  }

  // manifests
  const dupes = [], orphans = [], badLines = [], missingClip = [], ghostTakes = [], unreadable = []; let clipRows = 0, unlabeled = 0;
  const probeRows = [];
  for (const tag of TAGS) {
    const mf = path.join(p.dataset, tag, 'manifest.jsonl'); let text;
    try { text = await fsp.readFile(mf, 'utf8'); } catch (e) { if (e.code !== 'ENOENT') unreadable.push(`${tag}: ${e.code || e.message}`); continue; }
    const seen = new Set(), ref = new Set(); let n = 0;
    for (const line of text.split(/\r?\n/)) {
      n++; if (!line.trim()) continue;
      let r; try { r = JSON.parse(line); } catch { badLines.push(`${tag} line ${n}`); continue; }
      if (!r || typeof r.clip_id !== 'string') { badLines.push(`${tag} line ${n}`); continue; }
      clipRows++; if (seen.has(r.clip_id)) dupes.push(r.clip_id); seen.add(r.clip_id);
      const cf = path.join(p.dataset, tag, 'clips', r.clip_id + '.mp4'); ref.add(r.clip_id + '.mp4');
      let st = null; try { st = await fsp.stat(cf); } catch {}
      if (!st || st.size === 0) missingClip.push(r.clip_id); else probeRows.push({ id: r.clip_id, file: cf, dur: r.duration });
      if (r.take_id && !takes.has(r.take_id)) ghostTakes.push(r.take_id);
      if (typeof r.text === 'string' && BADTEXT.test(r.text)) badText.push(r.clip_id);
    }
    for (const f of await fsp.readdir(path.join(p.dataset, tag, 'clips')).catch(() => [])) if (f.endsWith('.mp4') && !ref.has(f)) orphans.push(f);
  }
  const labeled = new Set(); for (const tag of TAGS) { try { for (const l of (await fsp.readFile(path.join(p.dataset, tag, 'manifest.jsonl'), 'utf8')).split(/\r?\n/)) { try { labeled.add(JSON.parse(l).take_id); } catch {} } } catch {} }
  for (const t of good) if ((t.meta.prompt_text || t.meta.type === 'spoken-natural') && !labeled.has(t.id)) unlabeled++;
  if (unreadable.length) T('data.manifest.read', 'Clip list readable', 'fail', `Could not read the clip list: ${list(unreadable)}.`, 'Close any program that has the file open and try again.');
  if (clipRows || badLines.length) {
    T('data.manifest.parse', 'Clip list is valid', badLines.length ? 'fail' : 'ok', badLines.length ? `Bad lines in the clip list: ${list(badLines)}. The app ignores them, so those clips are invisible.` : `${plural(clipRows, 'clip')} listed, every line is valid.`,
      badLines.length ? 'Open dataset\\<tag>\\manifest.jsonl in a text editor and fix or remove the damaged lines, or run "node label.mjs --force" to rebuild the list from your takes (it keeps a copy of bad lines).' : '');
    T('data.manifest.clips', 'Clip files exist', missingClip.length ? 'fail' : 'ok', missingClip.length ? `Listed but missing or empty: ${list(missingClip)}.` : 'Every listed clip has a file.', missingClip.length ? 'Run "node label.mjs --force --take <take id>" for the affected take to cut the clip again.' : '');
    if (dupes.length) T('data.manifest.dupes', 'No duplicate clips', 'warn', `Listed more than once: ${list([...new Set(dupes)])}.`, 'Run "node label.mjs --force" for the affected takes; it rewrites their clips once.');
    T('data.manifest.orphans', 'No stray clip files', orphans.length ? 'warn' : 'ok', orphans.length ? `${plural(orphans.length, 'clip file')} not in the list: ${list(orphans)}.` : 'No stray clip files.', orphans.length ? 'Usually leftovers from an interrupted labeling run. Safe to ignore; run label again to tidy. Nothing is deleted automatically.' : '');
    if (ghostTakes.length) T('data.manifest.takes', 'Clips match takes', 'warn', `Clips refer to takes that no longer exist: ${list([...new Set(ghostTakes)])}.`, 'Fine if you deleted those takes on purpose. They can be excluded on the Review tab.');
    if (unlabeled) T('data.unlabeled', 'Takes waiting to be cut', 'ok', `${plural(unlabeled, 'take')} not cut into clips yet. This happens when you press Build my model.`);
    if (deep && ffmpeg && fs.existsSync(ffmpeg) && probeRows.length) {
      const sample = probeRows.slice(-probeLimit), bad = [];
      await mapLimit(sample, 3, async (r) => { const pr = await probeMedia(r.file, ffmpeg); if (!pr.ok || !pr.video || (pr.duration != null && typeof r.dur === 'number' && Math.abs(pr.duration - r.dur) > 0.5)) bad.push(r.id); });
      T('data.clips.media', 'Clips play', bad.length ? 'fail' : 'ok', bad.length ? `Damaged or wrong length: ${list(bad)}.` : `Checked ${plural(sample.length, 'clip')}; all play with the expected length.`, bad.length ? 'Run "node label.mjs --force --take <take id>" for the affected take.' : '');
    }
  } else if (good.length) T('data.manifest.none', 'Clip list', 'ok', 'No clips cut yet.');
  return C;
}

/* ---------- profile meta ---------- */
export async function metaCheck(p) {
  try {
    const m = await readJsonFile(p.meta);
    if (!m || typeof m !== 'object' || Array.isArray(m)) throw new Error('not an object');
    return mk('data.profile', 'Your recordings', 'Profile file', 'ok', `Profile "${m.name || p.slug}" loads.`);
  } catch (e) { return mk('data.profile', 'Your recordings', 'Profile file', e.code === 'ENOENT' ? 'warn' : 'fail', 'The profile file could not be read: ' + (e.code || e.message), 'Restore profile.json from a backup, or create the profile again. Recordings are not affected.'); }
}
