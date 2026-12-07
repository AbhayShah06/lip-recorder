// Live mode: global hotkeys, the Python worker, and a small always-on-top overlay that never takes focus.
const { app, BrowserWindow, globalShortcut, ipcMain, screen } = require('electron');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');
const { pathToFileURL } = require('url');

let worker = null, overlay = null, buf = '', last = {}, starting = false;
const ROOT = path.join(__dirname, '..');

// Escape stops listening, but is only grabbed while listening so it works normally in other apps otherwise.
function escGrab(on) {
  try {
    if (on && !globalShortcut.isRegistered('Escape')) globalShortcut.register('Escape', () => { cmd({ cmd: 'cancel' }); hideOverlay(); });
    else if (!on && globalShortcut.isRegistered('Escape')) globalShortcut.unregister('Escape');
  } catch {}
}

// The Train / Record / Test pages hold the camera while they are open. Live mode needs it, so let those pages go first.
function appWin() { return BrowserWindow.getAllWindows().find((w) => w !== overlay && !w.isDestroyed() && /^http:\/\/127\.0\.0\.1/.test(w.webContents.getURL())); }
let camTaken = false;
function releasePageCamera() {
  const w = appWin(); if (!w) return;
  camTaken = true;
  w.webContents.executeJavaScript("document.querySelectorAll('video').forEach(function(v){try{v.srcObject&&v.srcObject.getTracks().forEach(function(t){t.stop()})}catch(e){}})").catch(() => {});
}
function restorePageCamera() {
  if (!camTaken) return; camTaken = false;
  const w = appWin(); if (!w) return;
  if (/\/(train|index|live)\.html|\/$/.test(new URL(w.webContents.getURL()).pathname)) w.webContents.reload();   // those pages reopen the camera on load
}

function hideOverlay() { try { overlay && !overlay.isDestroyed() && overlay.hide(); } catch {} escGrab(false); }   // Esc is only grabbed while the box is on screen

function send(m) { try { overlay && !overlay.isDestroyed() && overlay.webContents.send('live:event', m); } catch {} }
function cmd(c) { try { worker && worker.stdin.writable && worker.stdin.write(JSON.stringify(c) + '\n'); } catch {} }

function showOverlay() {
  escGrab(true);
  if (overlay && !overlay.isDestroyed()) { overlay.showInactive(); return; }
  const { workArea } = screen.getPrimaryDisplay();
  overlay = new BrowserWindow({
    width: 320, height: 150, x: workArea.x + workArea.width - 336, y: workArea.y + workArea.height - 166,
    frame: false, transparent: true, alwaysOnTop: true, focusable: false, skipTaskbar: true, resizable: false, show: false,
    webPreferences: { preload: path.join(__dirname, 'preload-overlay.js'), contextIsolation: true, sandbox: true },
  });
  overlay.setAlwaysOnTop(true, 'screen-saver');
  overlay.loadFile(path.join(__dirname, 'overlay.html')).then(() => { overlay.showInactive(); for (const m of Object.values(last)) send(m); });
}

async function profileDir() {
  const mod = await import(pathToFileURL(path.join(ROOT, 'paths.mjs')).href);
  const slug = mod.activeSlug();
  return slug ? mod.resolveProfile(slug).dir : '';
}

async function ensureWorker() {
  if (worker || starting) return;
  starting = true;
  try {
    const py = process.env.LIP_ENGINE_PY || path.join(ROOT, 'ml', '.venv', 'Scripts', 'python.exe');
    if (!fs.existsSync(py)) { send({ ev: 'error', message: 'The model engine is not installed.', fix: 'Set up ml/.venv (see ml/README.md).' }); return; }
    const dir = await profileDir();
    worker = spawn(py, [path.join(ROOT, 'live', 'worker.py')], {
      cwd: path.join(ROOT, 'live'), windowsHide: true,
      env: { ...process.env, LIP_PROFILE_DIR: dir, PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8', OMP_NUM_THREADS: '2' },
    });
    worker.stdout.on('data', (d) => {
      buf += d.toString('utf8');
      let i; while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 1);
        try { const m = JSON.parse(line); if (m.ev === 'state') { if (m.state === 'ON') releasePageCamera(); else setTimeout(restorePageCamera, 2500); } last[m.ev === 'result' ? 'result' : m.ev] = m; send(m); } catch {}
      }
    });
    worker.stderr.on('data', (d) => { try { fs.appendFileSync(path.join(dir || ROOT, 'live-worker.log'), d); } catch {} });
    worker.on('exit', (code) => { last = {}; worker = null; buf = ''; send({ ev: 'state', state: 'OFF' }); if (code) send({ ev: 'error', message: 'The live engine stopped (code ' + code + ').', fix: 'Press Ctrl+Alt+L to retry.' }); });
  } catch (e) { send({ ev: 'error', message: 'Live mode could not start: ' + (e && e.message || e), fix: 'Restart the app.' }); worker = null; }
  finally { starting = false; }
}

async function toggle() {
  showOverlay();
  if (!worker || !(last.state && last.state.state === 'ON')) releasePageCamera();
  if (!worker) { await ensureWorker(); if (!worker) return; setTimeout(() => cmd({ cmd: 'start' }), 600); return; }
  cmd({ cmd: 'toggle' });
}

function register() {
  const keys = { 'Ctrl+Alt+L': toggle, 'Ctrl+Alt+T': () => cmd({ cmd: 'typing', on: !(last.ready && last.ready._typing) }), 'Ctrl+Alt+K': () => cmd({ cmd: 'kill' }) };
  let typingOn = true;
  keys['Ctrl+Alt+T'] = () => { typingOn = !typingOn; cmd({ cmd: 'typing', on: typingOn }); };
  ipcMain.on('live:cmd', (_e, c) => { if (c && c.cmd === 'typing') typingOn = !!c.on; if (c && ['typing', 'toggle', 'kill'].includes(c.cmd)) cmd(c); });
  const failed = [];
  for (const [k, fn] of Object.entries(keys)) { try { if (!globalShortcut.register(k, fn)) failed.push(k); } catch { failed.push(k); } }
  return failed;
}

function stop() { try { cmd({ cmd: 'quit' }); setTimeout(() => worker && worker.kill(), 1500); } catch {} globalShortcut.unregisterAll(); }

module.exports = { register, stop, toggle };
