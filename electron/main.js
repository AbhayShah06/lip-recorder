// Lip Recorder: Windows desktop shell. Runs the local server in-process and shows it in a locked-down window.
const { app, BrowserWindow, dialog, session, nativeTheme, shell, ipcMain, Tray, Menu, nativeImage } = require('electron');
const path = require('node:path');
const fs = require('node:fs');
const { pathToFileURL } = require('node:url');
const { createEngine, isReady: engineReady, paths: enginePaths } = require('./engine-setup');

const ROOT = path.join(__dirname, '..');
const ICON = path.join(ROOT, 'build', 'icon.ico');
app.setAppUserModelId('com.abhayshah.liprecorder');
// Installed build: the program folder is read-only, so recordings and models live in the user's AppData
// (kept on uninstall unless the user chooses to delete them). Dev runs keep using the project folder.
// Dev runs keep their original settings folder (it holds the Train position and window size), whatever productName says.
app.setPath('userData', path.join(app.getPath('appData'), 'lip-recorder'));
if (app.isPackaged) {
  process.env.LIP_DATA_DIR = app.getPath('userData');   // overridden below when this PC already has recordings in the project folder
  process.env.FFMPEG = process.env.FFMPEG || path.join(process.resourcesPath, 'bin', 'ffmpeg.exe');
  const enginePy = path.join(process.resourcesPath, 'engine', 'python.exe');   // optional bundled Python engine
  if (fs.existsSync(enginePy)) process.env.LIP_ENGINE_PY = enginePy;
  // No bundled engine yet: reuse this PC's development engine and model files if they exist (optional engine.json overrides).
  try {
    const cfg = (() => { try { return JSON.parse(fs.readFileSync(path.join(app.getPath('userData'), 'engine.json'), 'utf8')); } catch { return {}; } })();
    const dev = cfg.project || process.env.LIP_PROJECT || '';   // optional: a source checkout whose ml/.venv and models this install should reuse
    if (!dev) throw new Error('no project folder');
    const py = cfg.python || path.join(dev, 'ml', '.venv', 'Scripts', 'python.exe');
    const pre = cfg.pretrained || path.join(dev, 'ml', 'models', 'pretrained');
    // Keep ONE copy of the recordings/models: if the development folder already holds the active profile, use it.
    if (fs.existsSync(path.join(dev, 'profiles', 'active.json'))) process.env.LIP_DATA_DIR = dev;
    if (!process.env.LIP_ENGINE_PY && fs.existsSync(py)) process.env.LIP_ENGINE_PY = py;
    if (!process.env.LIP_PRETRAINED_DIR && fs.existsSync(pre)) process.env.LIP_PRETRAINED_DIR = pre;
  } catch {}
}
// First-run engine (installed app only): Python, packages, models and ffmpeg live in %LOCALAPPDATA%lip-recorder-engine.
// Once it is ready it takes precedence over the development fallback above.
const engine = app.isPackaged ? createEngine({ appRoot: ROOT, onReady: () => applyEngineEnv() }) : null;
let serverMod = null;
function applyEngineEnv() {
  if (!app.isPackaged || !engineReady()) return;
  const P = enginePaths();
  process.env.LIP_ENGINE_PY = P.py; process.env.LIP_PRETRAINED_DIR = P.pretrained; process.env.FFMPEG = P.ffmpeg;
  try { if (serverMod) serverMod.refreshEngine(); } catch (e) { log('engine refresh failed', e); }
}
function devEngineUsable() {
  const py = process.env.LIP_ENGINE_PY, pre = process.env.LIP_PRETRAINED_DIR;
  return !!(py && fs.existsSync(py) && pre && fs.existsSync(path.join(pre, 'lipread_enc.onnx')));
}
// Show the setup page first when neither the installed engine nor a development engine can run transcription.
const needsSetup = () => app.isPackaged && !engineReady() && !devEngineUsable();
// Injected into every page while setup is pending: a bottom bar that follows progress and never blocks recording.
const SETUP_BANNER = `(function(){
  if (location.pathname === '/setup.html' || document.getElementById('lipEngineBanner')) return;
  var b = document.createElement('div'); b.id = 'lipEngineBanner'; b.setAttribute('role', 'status');
  b.style.cssText = 'position:fixed;left:16px;right:16px;bottom:16px;z-index:9999;display:flex;gap:12px;align-items:center;justify-content:space-between;background:#15171b;color:#e9ebef;border:1px solid #363b45;border-radius:12px;padding:10px 14px;font:14px/1.4 "Segoe UI",system-ui,sans-serif;box-shadow:0 8px 24px rgba(0,0,0,.35)';
  var t = document.createElement('span'), a = document.createElement('a');
  a.href = '/setup.html'; a.textContent = 'Open setup'; a.style.cssText = 'color:#78a9ff;font-weight:600;white-space:nowrap;text-decoration:none';
  b.appendChild(t); b.appendChild(a); document.body.appendChild(b);
  var timer = 0;
  function tick() { fetch('/api/engine', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (s) {
    if (s.ready) { b.remove(); clearInterval(timer); return; }
    if (s.running) { var p = (s.steps || []).filter(function (x) { return x.state === 'running'; })[0];
      t.textContent = 'Setting up the lip-reading engine' + (p ? ': ' + p.title.toLowerCase() + (p.percent != null ? ' ' + p.percent + '%' : '') : '') + '. You can keep recording.'; }
    else t.textContent = s.failed ? 'Lip-reading setup stopped. Recording still works.' : 'Lip reading is not set up yet. It is a one-time download of about 1 GB. Recording still works.';
  }).catch(function () {}); }
  tick(); timer = setInterval(tick, 3000);
})();`;

let win = null, srv = null, origin = '', quitting = false, isQuitting = false, tray = null, toldTray = false;
const logDir = () => { const d = path.join(app.getPath('userData'), 'logs'); fs.mkdirSync(d, { recursive: true }); return d; };
function log(...a) {
  try { fs.appendFileSync(path.join(logDir(), 'main.log'), `${new Date().toISOString()} ${a.map(String).join(' ')}\n`); } catch {}
  console.log(...a);
}
function showWin() { if (!win || win.isDestroyed()) { createWindow().catch((e) => log('reopen failed', e)); return; } if (win.isMinimized()) win.restore(); win.show(); win.focus(); }
function makeTray() {
  const png = path.join(ROOT, 'build', 'icon.png');
  let img = fs.existsSync(png) ? nativeImage.createFromPath(png).resize({ width: 16, height: 16 }) : nativeImage.createEmpty();
  tray = new Tray(img); tray.setToolTip('Lip Recorder (Ctrl+Alt+L to read lips)');
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: 'Open Lip Recorder', click: showWin },
    { label: 'Start / stop reading lips (Ctrl+Alt+L)', click: () => { try { require('./live').toggle(); } catch (e) { log('live toggle', e); } } },
    { type: 'separator' },
    { label: 'Quit Lip Recorder', click: () => { isQuitting = true; app.quit(); } },
  ]));
  tray.on('click', showWin);
}
let shownCrash = false;
function crash(title, err) {
  log('ERROR', title, err && err.stack || err);
  if (shownCrash) return; shownCrash = true;
  dialog.showMessageBoxSync({ type: 'error', title: 'Lip Recorder', message: title, detail: `${err && err.message || err || ''}\n\nLog: ${path.join(logDir(), 'main.log')}` });
}
process.on('uncaughtException', (e) => crash('Something went wrong', e));
process.on('unhandledRejection', (e) => log('unhandledRejection', e && e.stack || e));

// ---- window state ----
const stateFile = () => path.join(app.getPath('userData'), 'window.json');
function loadState() { try { return JSON.parse(fs.readFileSync(stateFile(), 'utf8')); } catch { return {}; } }
function saveState() {
  if (!win || win.isDestroyed()) return;
  try { const b = win.getNormalBounds(); fs.writeFileSync(stateFile(), JSON.stringify({ ...b, max: win.isMaximized() })); } catch {}
}

// ---- preflight: warn about things that will bite later, never block ----
function preflight() {
  const warns = [];
  try {
    const s = fs.statfsSync(ROOT); const freeGb = (s.bavail * s.bsize) / 1e9;
    if (freeGb < 5) warns.push(`Only ${freeGb.toFixed(1)} GB free on this drive. Recording uses roughly 0.5 GB per 10 minutes.`);
  } catch {}
  const ff = process.env.FFMPEG || path.join(ROOT, 'resources', 'bin', 'ffmpeg.exe');
  if (!fs.existsSync(ff)) warns.push('ffmpeg was not found, so clips cannot be cut for training yet. Set the FFMPEG environment variable to its path.');
  if (!fs.existsSync(process.env.LIP_ENGINE_PY || path.join(ROOT, 'ml', '.venv', 'Scripts', 'python.exe'))) warns.push(app.isPackaged
    ? 'The lip-reading engine is not set up yet. Recording and training phrases work; transcription starts after the one-time setup (the bar at the bottom of the window).'
    : 'The lip-reading model is not installed yet. Recording and training phrases work; transcription needs ml/.venv (see ml/README.md).');
  return warns;
}

const errorPage = (title, detail) => 'data:text/html;charset=utf-8,' + encodeURIComponent(`<!doctype html><meta charset=utf-8><title>Lip Recorder</title>
<style>:root{color-scheme:dark light}body{font:15px/1.5 "Segoe UI Variable","Segoe UI",system-ui,sans-serif;margin:0;display:grid;place-items:center;min-height:100vh;background:#0d0e11;color:#e8eaee}
main{max-width:460px;padding:24px}h1{font-size:20px;font-weight:600;margin:0 0 8px}p{margin:0 0 16px;color:#9aa1ad}
button{font:inherit;padding:10px 16px;border-radius:10px;border:0;background:#5b96ff;color:#06090f;font-weight:600;cursor:pointer}
button:focus-visible{outline:2px solid #fff;outline-offset:2px}code{display:block;white-space:pre-wrap;background:#15171b;padding:12px;border-radius:8px;color:#c9ced6;font-size:13px;margin:0 0 16px}</style>
<main><h1>${title}</h1><p>Your recordings are safe. Nothing was lost.</p><code>${detail.replace(/[<&]/g, (c) => ({ '<': '&lt;', '&': '&amp;' }[c]))}</code><button onclick="location.href='${origin || ''}/'">Try again</button></main>`);

async function createWindow() {
  const st = loadState();
  win = new BrowserWindow({
    width: st.width || 1280, height: st.height || 820, x: st.x, y: st.y, minWidth: 1024, minHeight: 680,
    show: false, title: 'Lip Recorder', icon: fs.existsSync(ICON) ? ICON : undefined, autoHideMenuBar: true,
    backgroundColor: nativeTheme.shouldUseDarkColors ? '#0d0e11' : '#f5f5f7',
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, spellcheck: false },
  });
  win.removeMenu();
  if (st.max) win.maximize();
  win.once('ready-to-show', () => win.show());
  win.on('close', (e) => {
    saveState();
    if (!isQuitting) {            // closing the window keeps Lip Recorder (and Ctrl+Alt+L) running in the tray
      e.preventDefault(); win.hide();
      if (tray && !toldTray) { toldTray = true; try { tray.displayBalloon({ title: 'Lip Recorder is still running', content: 'It lives in the system tray so Ctrl+Alt+L keeps working. Right-click the tray icon to quit.' }); } catch {} }
    }
  });
  // Closing the window hides it to the tray: let go of the camera then, so it is only on while the window is open or Ctrl+Alt+L is listening.
  let camHeld = false;
  win.on('hide', () => {
    try { camHeld = true; win.webContents.executeJavaScript("document.querySelectorAll('video').forEach(function(v){try{v.srcObject&&v.srcObject.getTracks().forEach(function(t){t.stop()})}catch(e){}})").catch(() => {}); } catch {}
  });
  win.on('show', () => {
    if (!camHeld) return; camHeld = false;
    try { if (/\/(train|index|live)\.html|\/$/.test(new URL(win.webContents.getURL()).pathname)) win.webContents.reload(); } catch {}
  });
  win.on('closed', () => { win = null; });

  const wc = win.webContents;
  wc.setWindowOpenHandler(() => ({ action: 'deny' }));
  wc.on('will-navigate', (e, url) => { if (!url.startsWith(origin) && !url.startsWith('data:text/html')) { e.preventDefault(); log('blocked navigation', url); } });
  wc.on('did-fail-load', (_e, code, desc, url, isMain) => { if (isMain && code !== -3) { log('did-fail-load', code, desc, url); win.loadURL(errorPage('The app could not load its screen', `${desc} (${code})`)); } });
  wc.on('render-process-gone', (_e, d) => { log('render-process-gone', d.reason); if (d.reason !== 'clean-exit' && win) win.loadURL(errorPage('The window crashed', `Reason: ${d.reason}`)); });
  wc.on('unresponsive', () => log('window unresponsive'));
  wc.on('did-finish-load', () => { if (needsSetup()) wc.executeJavaScript(SETUP_BANNER).catch(() => {}); });

  // A page may redirect itself (e.g. to onboarding), which aborts the first navigation: not an error.
  try { await win.loadURL(origin + (needsSetup() ? '/setup.html' : '/')); } catch (e) { if (!/ERR_ABORTED|-3\b/.test(String(e && e.message))) throw e; }
  const warns = preflight();
  if (warns.length) {
    const msg = warns.map((w) => w.replace(/\\/g, '\\\\').replace(/'/g, "\\'")).join('\\n\\n');
    wc.executeJavaScript(`window.dispatchEvent(new CustomEvent('hush:preflight',{detail:'${msg}'}))`).catch(() => {});
    log('preflight', warns.join(' | '));
  }
}

if (!app.requestSingleInstanceLock()) { app.quit(); }
else {
  app.on('second-instance', () => showWin());
  app.whenReady().then(async () => {
    try {
      applyEngineEnv();
      const mod = await import(pathToFileURL(path.join(ROOT, 'server.mjs')).href);
      serverMod = mod;
      srv = await mod.startServer({ openPath: (p) => shell.openPath(p), engine });
      origin = `http://127.0.0.1:${srv.port}`;
    } catch (e) { crash('Lip Recorder could not start its local server', e); app.exit(1); return; }
    try { require('./updater').init({ app, shell, log }); } catch (e) { log('updater init failed', e); }   // checks the public release feed in the background; never blocks startup

    // Only the camera/mic permission for our own origin; everything else is denied.
    const ok = (wc, perm, url) => perm === 'media' && String(url || wc?.getURL?.() || '').startsWith(origin);
    session.defaultSession.setPermissionRequestHandler((wc, perm, cb, d) => cb(ok(wc, perm, d && d.requestingUrl)));
    session.defaultSession.setPermissionCheckHandler((wc, perm, reqUrl) => ok(wc, perm, reqUrl));
    ipcMain.handle('open-path', (_e, p) => (typeof p === 'string' && path.resolve(p).startsWith(path.resolve(ROOT))) ? shell.openPath(p) : '');

    try { app.setLoginItemSettings({ openAtLogin: false }); } catch {}      // never start with Windows
    try { makeTray(); } catch (e) { log('tray failed', e); }
    try { await createWindow(); } catch (e) { crash('Lip Recorder could not open its window', e); }
    try {   // Live mode: Ctrl+Alt+L toggles the lip-reading transcriber (typing stays OFF until Ctrl+Alt+T)
      const failed = require('./live').register();
      if (failed.length) console.warn('Hotkeys already taken by another app:', failed.join(', '));
    } catch (e) { console.error('live mode unavailable', e); }
    app.on('activate', () => { if (!win) createWindow(); });
  });
  app.on('window-all-closed', () => { /* stay in the tray */ });
  app.on('before-quit', async (e) => {
    isQuitting = true;
    try { require('./live').stop(); } catch {}
    try { if (engine) engine.stop(); } catch {}
    if (quitting || !srv) return; e.preventDefault(); quitting = true;
    try { await srv.close(); } catch {} app.exit(0);
  });
}

