// Update checks for Lip Recorder.
// Reads the public GitHub release list, offers a newer installer that has a published SHA-256 digest,
// downloads it when the user asks, verifies it, and opens it when the user asks. Nothing is installed
// without the user going through the Windows installer prompt.
//
// The module runs in the Electron main process (server.mjs is imported there) and also under plain
// `node server.mjs`. It must not require('electron') at load time.
//
// Wiring:
//   init({ app, shell, log })   once from the main process (optional; sets the version, data folder and opener)
//   routes(req, res, url)       from the HTTP server; returns true when it handled the request
//   GET  /api/update/status     cached state; starts a background check when the last attempt is 30+ minutes old
//   POST /api/update/check      check now (manual)
//   POST /api/update/download   start the download of the offered installer (returns at once; poll status)
//   POST /api/update/open       open the verified installer (only after the user clicked)
'use strict';
const fs = require('fs');
const fsp = require('fs/promises');
const path = require('path');
const os = require('os');
const crypto = require('crypto');
const { finished } = require('stream/promises');
const { spawn } = require('child_process');

const OWNER = 'AbhayShah06', REPO = 'lip-recorder';
const RELEASES_URL = `https://api.github.com/repos/${OWNER}/${REPO}/releases?per_page=30`;
const ASSET_PREFIX = `https://github.com/${OWNER}/${REPO}/releases/download/`;
const UA = 'lip-recorder-updater';
const STALE_MS = 30 * 60 * 1000;          // status() starts a background check after this long
const PERIODIC_MS = 6 * 60 * 60 * 1000;   // a running app re-checks this often
const LAUNCH_DELAY_MS = 5000;             // first check after launch, so startup is not held up
const CHECK_TIMEOUT_MS = 20 * 1000;
const DOWNLOAD_TIMEOUT_MS = 15 * 60 * 1000;
const installerName = (v) => `Lip-Recorder-Setup-${v}.exe`;
const INSTALLER_RE = /^Lip-Recorder-Setup-(.+)\.exe$/;

class UpdateError extends Error {}

/* ---------- versions (semver with pre-release ordering) ---------- */

function parseVersion(s) {
  const m = /^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/.exec(String(s || '').trim());
  if (!m) return null;
  const pre = m[4] ? m[4].split('.') : [];
  if (pre.some((id) => id === '')) return null;
  return { major: +m[1], minor: +m[2], patch: +m[3], pre };
}

function cmpIdent(a, b) {
  const na = /^\d+$/.test(a), nb = /^\d+$/.test(b);
  if (na && nb) { const x = BigInt(a), y = BigInt(b); return x < y ? -1 : x > y ? 1 : 0; }
  if (na) return -1;                       // numeric identifiers sort before alphanumeric ones
  if (nb) return 1;
  return a < b ? -1 : a > b ? 1 : 0;
}

function cmpParsed(a, b) {
  for (const k of ['major', 'minor', 'patch']) if (a[k] !== b[k]) return a[k] < b[k] ? -1 : 1;
  if (!a.pre.length && !b.pre.length) return 0;
  if (!a.pre.length) return 1;             // 0.3.0 > 0.3.0-beta.2
  if (!b.pre.length) return -1;
  const n = Math.max(a.pre.length, b.pre.length);
  for (let i = 0; i < n; i++) {
    if (i >= a.pre.length) return -1;      // shorter pre-release list sorts first
    if (i >= b.pre.length) return 1;
    const c = cmpIdent(a.pre[i], b.pre[i]);
    if (c) return c;
  }
  return 0;
}

// -1, 0 or 1; null when either side is not a version
function compareVersions(a, b) {
  const pa = parseVersion(a), pb = parseVersion(b);
  return pa && pb ? cmpParsed(pa, pb) : null;
}

function normalise(v) {
  const p = parseVersion(v); if (!p) return null;
  return `${p.major}.${p.minor}.${p.patch}` + (p.pre.length ? '-' + p.pre.join('.') : '');
}

/* ---------- release selection ---------- */

// Highest eligible release newer than `current`. Eligible means: not a draft, a version tag,
// an asset named exactly Lip-Recorder-Setup-<version>.exe, a sha256 digest, and a download URL on this repo.
// Pre-releases are included; they are ordered by semver, so 0.3.0-beta.2 sorts below 0.3.0.
function pickRelease(releases, current) {
  if (!parseVersion(current)) throw new Error('current version is not a semver string: ' + current);
  const cur = parseVersion(current);
  let best = null;
  for (const r of Array.isArray(releases) ? releases : []) {
    if (!r || r.draft) continue;
    const version = normalise(String(r.tag_name || ''));
    if (!version) continue;
    const pv = parseVersion(version);
    if (cmpParsed(pv, cur) <= 0) continue;
    if (best && cmpParsed(pv, parseVersion(best.version)) <= 0) continue;
    const want = installerName(version);
    const asset = (Array.isArray(r.assets) ? r.assets : []).find((a) => a && a.name === want);
    if (!asset) continue;
    const dig = /^sha256:([0-9a-f]{64})$/i.exec(String(asset.digest || ''));
    if (!dig) continue;                                   // no digest, nothing to verify against
    const url = String(asset.browser_download_url || '');
    if (!url.toLowerCase().startsWith(ASSET_PREFIX.toLowerCase())) continue;
    best = {
      version, name: want, url, size: Number(asset.size) || 0, sha256: dig[1].toLowerCase(),
      prerelease: !!r.prerelease, tag: String(r.tag_name), published: r.published_at || null,
      notes: r.html_url || null
    };
  }
  return best;
}

/* ---------- files ---------- */

function sha256File(file) {
  return new Promise((resolve, reject) => {
    const h = crypto.createHash('sha256');
    fs.createReadStream(file).on('data', (d) => h.update(d)).on('error', reject).on('end', () => resolve(h.digest('hex')));
  });
}

async function removeStale(dir, current, { inFlight = false, fileInUse = null } = {}) {
  let names = [];
  try { names = await fsp.readdir(dir); } catch { return []; }
  const removed = [];
  for (const n of names) {
    const full = path.join(dir, n);
    let kill = false;
    if (n.endsWith('.exe.part')) kill = !inFlight;                     // interrupted download
    else {
      const m = INSTALLER_RE.exec(n);
      if (m) { const c = compareVersions(m[1], current); kill = c !== null && c <= 0; }   // this version or older is installed
    }
    if (!kill) continue;
    if (fileInUse && fileInUse === full) continue;
    try { await fsp.rm(full, { force: true }); removed.push(n); } catch {}
  }
  return removed;
}

/* ---------- core (everything injected; tests drive this) ---------- */

function createUpdater(initialDeps) {
  const deps = Object.assign({ now: () => Date.now(), log: () => {} }, initialDeps);
  if (!parseVersion(deps.currentVersion)) throw new Error('bad currentVersion: ' + deps.currentVersion);

  const st = { latest: null, upToDate: false, checkedAt: null, lastAttempt: null, checkError: null, error: null, file: null, downloading: null, checking: false, manual: false };
  let checkP = null, dlP = null, started = false, timers = [];

  function view() {
    const L = st.latest;
    return {
      current: deps.currentVersion,
      checking: st.checking,
      upToDate: st.upToDate,
      latest: L ? { version: L.version, prerelease: L.prerelease, size: L.size, published: L.published, notes: L.notes } : null,
      checkedAt: st.checkedAt,
      checkError: st.checkError,
      error: st.error,
      downloading: st.downloading ? { version: st.downloading.version, received: st.downloading.received, total: st.downloading.total } : null,
      ready: !!(L && st.file && st.file.version === L.version),
      readyVersion: st.file ? st.file.version : null,
      manual: st.manual
    };
  }

  function networkError(e) {
    if (e instanceof UpdateError) return e.message;
    return 'Could not reach GitHub. Check your internet connection and try again.';
  }

  async function verifyExisting(cand) {
    const p = path.join(deps.downloadDir, cand.name);
    try {
      const stat = await fsp.stat(p);
      if (cand.size && stat.size !== cand.size) return;
      if ((await sha256File(p)) === cand.sha256) st.file = { path: p, version: cand.version, sha256: cand.sha256 };
    } catch {}
  }

  function checkNow({ manual = false } = {}) {
    if (checkP) { if (manual) st.manual = true; return checkP; }   // duplicate checks share one request
    st.checking = true; st.manual = manual; st.checkError = null; st.lastAttempt = deps.now();
    checkP = (async () => {
      await null;
      try {
        const res = await deps.fetch(RELEASES_URL, {
          headers: { 'User-Agent': UA, Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28' },
          signal: AbortSignal.timeout(CHECK_TIMEOUT_MS)
        });
        if (res.status === 403 || res.status === 429) throw new UpdateError('GitHub is limiting update checks for now. Try again later.');
        if (!res.ok) throw new UpdateError(`GitHub answered with HTTP ${res.status}.`);
        const list = await res.json();
        const cand = pickRelease(list, deps.currentVersion);
        st.checkedAt = deps.now();
        st.upToDate = !cand;
        st.latest = cand;
        if (cand) await verifyExisting(cand);
        else st.file = null;
      } catch (e) {
        st.checkError = networkError(e);
        deps.log('update check failed: ' + (e && e.message));
      } finally {
        st.checking = false; checkP = null;
      }
      return view();
    })();
    return checkP;
  }

  // Background check for status(): only when the last attempt is old enough.
  function maybeCheck() {
    if (checkP) return;
    if (st.lastAttempt !== null && deps.now() - st.lastAttempt < STALE_MS) return;
    checkNow().catch(() => {});
  }

  function downloadNow() {
    if (dlP) return Promise.resolve(view());
    const cand = st.latest;
    if (!cand) { st.error = 'There is no update to download. Check for updates first.'; return Promise.resolve(view()); }
    if (view().ready) return Promise.resolve(view());
    st.error = null;
    st.downloading = { version: cand.version, received: 0, total: cand.size };
    dlP = runDownload(cand).finally(() => { st.downloading = null; dlP = null; });
    return Promise.resolve(view());
  }

  async function runDownload(cand) {
    await null;
    await fsp.mkdir(deps.downloadDir, { recursive: true });
    const finalPath = path.join(deps.downloadDir, cand.name), part = finalPath + '.part';
    let ok = false;
    try {
      const res = await deps.fetch(cand.url, { headers: { 'User-Agent': UA }, signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS) });
      if (!res.ok || !res.body) throw new UpdateError(`Download failed (HTTP ${res.status}).`);
      const h = crypto.createHash('sha256');
      const ws = fs.createWriteStream(part);
      let received = 0;
      try {
        for await (const chunk of res.body) {
          h.update(chunk); received += chunk.length;
          if (st.downloading) st.downloading.received = received;
          if (!ws.write(chunk)) await new Promise((r) => ws.once('drain', r));
        }
        ws.end();
        await finished(ws);
      } catch (e) { ws.destroy(); throw e; }
      if (cand.size && received !== cand.size) throw new UpdateError('The download size does not match the release. It was discarded.');
      const digest = h.digest('hex');
      if (digest !== cand.sha256) throw new UpdateError('The installer checksum does not match the published SHA-256. It was discarded and not opened.');
      await fsp.rename(part, finalPath);
      st.file = { path: finalPath, version: cand.version, sha256: digest };
      ok = true;
    } catch (e) {
      st.error = networkError(e);
      deps.log('update download failed: ' + (e && e.message));
    } finally {
      if (!ok) await fsp.rm(part, { force: true }).catch(() => {});
    }
  }

  async function openNow() {
    if (!st.file) { st.error = 'Nothing has been downloaded yet.'; return view(); }
    const f = st.file;
    if (compareVersions(f.version, deps.currentVersion) <= 0) { st.error = 'That installer is not newer than the installed version.'; return view(); }
    try {
      if ((await sha256File(f.path)) !== f.sha256) { st.file = null; st.error = 'The downloaded installer changed on disk. Download it again.'; return view(); }
    } catch { st.file = null; st.error = 'The downloaded installer is missing. Download it again.'; return view(); }
    const err = await deps.openFile(f.path);
    if (err) st.error = 'Could not open the installer: ' + err;
    return view();
  }

  function start() {
    if (started) return;
    started = true;
    removeStale(deps.downloadDir, deps.currentVersion, { inFlight: !!dlP }).catch(() => {});
    const t1 = setTimeout(() => checkNow().catch(() => {}), LAUNCH_DELAY_MS);
    const t2 = setInterval(() => checkNow().catch(() => {}), PERIODIC_MS);
    t1.unref && t1.unref(); t2.unref && t2.unref();
    timers = [t1, t2];
  }

  function stop() { timers.forEach((t) => { clearTimeout(t); clearInterval(t); }); timers = []; started = false; }

  return {
    view, checkNow, maybeCheck, downloadNow, openNow, start, stop,
    cleanup: () => removeStale(deps.downloadDir, deps.currentVersion, { inFlight: !!dlP, fileInUse: st.file && st.file.path }),
    configure: (more) => Object.assign(deps, more)
  };
}

/* ---------- defaults for plain `node server.mjs` ---------- */

function defaultDownloadDir() {
  return path.join(process.env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming'), 'lip-recorder', 'updates');
}

function defaultOpen(file) {
  return new Promise((resolve) => {
    try {
      const c = spawn('explorer.exe', [file], { detached: true, stdio: 'ignore', windowsHide: false });
      c.once('error', (e) => resolve(e.message));
      c.once('spawn', () => { c.unref(); resolve(''); });
    } catch (e) { resolve(e.message); }
  });
}

function packageVersion() {
  try { return require('../package.json').version; } catch { return '0.0.0'; }
}

let instance = null;
function getInstance() {
  if (!instance) instance = createUpdater({
    currentVersion: packageVersion(), downloadDir: defaultDownloadDir(), fetch: globalThis.fetch, openFile: defaultOpen
  });
  return instance;
}

// Called once from the Electron main process. Optional: without it, the defaults above are used.
function init(opts = {}) {
  const { app, shell, log } = opts;
  const u = getInstance();
  const more = { log: log || (() => {}) };
  if (app && typeof app.getVersion === 'function') more.currentVersion = app.getVersion();
  if (app && typeof app.getPath === 'function') more.downloadDir = path.join(app.getPath('userData'), 'updates');
  if (shell && typeof shell.openPath === 'function') more.openFile = async (f) => (await shell.openPath(f)) || '';
  u.configure(more);
  u.start();
  return u;
}

const JSON_HEADERS = { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' };

// Answers the update routes for updater instance `u`. Returns true when the path is an update route
// (the response is then written, possibly after an async step), false otherwise.
function handle(u, req, res, url) {
  const p = url.pathname, m = req.method;
  if (!p.startsWith('/api/update/')) return false;
  const send = (code, body) => { res.writeHead(code, JSON_HEADERS); res.end(JSON.stringify(body)); };
  const fail = (e) => send(500, { error: String((e && e.message) || e).slice(0, 200) });
  const want = { '/api/update/status': 'GET', '/api/update/check': 'POST', '/api/update/download': 'POST', '/api/update/open': 'POST' };
  if (!(p in want)) { send(404, { error: 'unknown update route' }); return true; }
  if (m !== want[p]) { send(405, { error: 'method not allowed' }); return true; }
  if (p === '/api/update/status') { u.start(); u.maybeCheck(); send(200, u.view()); return true; }
  if (p === '/api/update/check') { u.checkNow({ manual: true }).then((v) => send(200, v), fail); return true; }
  if (p === '/api/update/download') { u.downloadNow().then((v) => send(202, v), fail); return true; }
  u.openNow().then((v) => send(200, v), fail);
  return true;
}

// What server.mjs calls.
function routes(req, res, url) {
  if (!url.pathname.startsWith('/api/update/')) return false;
  return handle(getInstance(), req, res, url);
}

module.exports = {
  init, routes, handle, createUpdater, pickRelease, parseVersion, compareVersions, normalise,
  installerName, removeStale, sha256File, RELEASES_URL, ASSET_PREFIX, STALE_MS
};
