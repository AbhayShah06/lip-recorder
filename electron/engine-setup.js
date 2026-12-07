// First-run engine for the installed app. Builds a private Python 3.12 engine under %LOCALAPPDATA%\lip-recorder-engine
// (never in Program Files or the app folder): python\, models\pretrained\, bin\ffmpeg.exe and a ready.json marker.
// Every step first checks whether it is already done, so Retry resumes where it stopped. Downloads resume with HTTP Range.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const https = require('node:https');
const crypto = require('node:crypto');
const { pipeline } = require('node:stream/promises');
const { Transform } = require('node:stream');
const { spawn, spawnSync } = require('node:child_process');

const ENGINE_VERSION = 1;          // bump when the package list or the model set changes: existing installs then re-run the steps
const PY_VERSION = '3.12.10';
const PY_ZIP = `https://www.python.org/ftp/python/${PY_VERSION}/python-${PY_VERSION}-embed-amd64.zip`;
const GET_PIP = 'https://bootstrap.pypa.io/get-pip.py';
const TORCH_INDEX = 'https://download.pytorch.org/whl/cpu';
const PYPI = 'https://pypi.org/simple';
const FFMPEG_ZIP = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip';
const HF = 'https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/';
const FACE_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
// Sizes and the SHA-256 of the main model match the values ml/doctor.py checks against upstream.
const MODELS = [
  { name: 'lipread_ctc.int8.onnx', url: HF + 'lipread_ctc.int8.onnx', size: 203357712, sha256: 'da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b' },
  { name: 'tokens.json', url: HF + 'tokens.json', size: 78452 },
  { name: 'quantization.json', url: HF + 'quantization.json', size: 1183 },
  { name: 'face_landmarker.task', url: FACE_URL, size: 3758596 },
];
const STEPS = [
  { id: 'python', title: 'Install Python 3.12', note: 'about 10 MB' },
  { id: 'pip', title: 'Install the package installer (pip)', note: 'about 2 MB' },
  { id: 'packages', title: 'Install the lip-reading packages (PyTorch CPU build included)', note: 'about 600 MB, the longest step' },
  { id: 'models', title: 'Download the lip-reading models and video tool (ffmpeg)', note: 'about 330 MB' },
  { id: 'check', title: 'Check the engine', note: 'under a minute' },
];
const NET_CODES = new Set(['ENOTFOUND', 'EAI_AGAIN', 'ECONNREFUSED', 'ECONNRESET', 'ETIMEDOUT', 'ENETUNREACH', 'EHOSTUNREACH', 'EPIPE']);

function engineDir() {
  if (process.env.LIP_ENGINE_DIR) return process.env.LIP_ENGINE_DIR;     // test override only
  return path.join(process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local'), 'lip-recorder-engine');
}
function paths(dir = engineDir()) {
  const pythonDir = path.join(dir, 'python'), pretrained = path.join(dir, 'models', 'pretrained'), bin = path.join(dir, 'bin');
  return {
    dir, pythonDir, py: path.join(pythonDir, 'python.exe'), pth: path.join(pythonDir, 'python312._pth'),
    pretrained, bin, ffmpeg: path.join(bin, 'ffmpeg.exe'), ffprobe: path.join(bin, 'ffprobe.exe'),
    downloads: path.join(dir, 'downloads'), state: path.join(dir, 'state'), stamp: path.join(dir, 'state', 'packages.json'),
    ready: path.join(dir, 'ready.json'), log: path.join(dir, 'setup.log'),
  };
}
const fileSize = (f) => { try { return fs.statSync(f).size; } catch { return 0; } };

// True when a finished setup exists for this engine version. Cheap enough to call on every status poll.
function isReady(dir = engineDir()) {
  const P = paths(dir);
  try { if (JSON.parse(fs.readFileSync(P.ready, 'utf8')).version !== ENGINE_VERSION) return false; } catch { return false; }
  return [P.py, P.ffmpeg, path.join(P.pretrained, 'lipread_enc.onnx'), path.join(P.pretrained, 'tokens.json')].every((f) => fs.existsSync(f));
}

function sha256File(f) {
  return new Promise((resolve, reject) => {
    const h = crypto.createHash('sha256');
    fs.createReadStream(f).on('data', (c) => h.update(c)).on('end', () => resolve(h.digest('hex'))).on('error', reject);
  });
}

// Plain-language text for network failures; anything else keeps its own message.
function friendly(e, url) {
  if (NET_CODES.has(e && e.code)) {
    let host = ''; try { host = new URL(url).host; } catch {}
    return new Error(`Could not reach ${host}. Check the internet connection, VPN or firewall, then press Retry.`);
  }
  return e instanceof Error ? e : new Error(String(e));
}

// GET with redirects. Resolves to the response, or null when a Range request is not satisfiable (partial file unusable).
function httpGet(url, from = 0, hops = 0) {
  return new Promise((resolve, reject) => {
    const headers = { 'User-Agent': 'Lip-Recorder-Setup' };
    if (from > 0) headers.Range = `bytes=${from}-`;
    const req = https.get(url, { headers }, (res) => {
      const code = res.statusCode || 0;
      if ([301, 302, 303, 307, 308].includes(code) && res.headers.location) {
        res.resume();
        if (hops >= 8) return reject(new Error('too many redirects while downloading'));
        return resolve(httpGet(new URL(res.headers.location, url).href, from, hops + 1));
      }
      if (code === 200 || code === 206) return resolve(res);
      res.resume();
      if (code === 416 && from > 0) return resolve(null);
      reject(new Error(`the download server answered HTTP ${code}`));
    });
    req.setTimeout(60000, () => req.destroy(new Error('the connection stalled for 60 seconds')));
    req.on('error', (e) => reject(friendly(e, url)));
  });
}

// Streams url to dest through dest.part so an interrupted download keeps its bytes and resumes next time.
async function download(url, dest, { size, sha256, onProgress, isCancelled } = {}) {
  const part = dest + '.part';
  let have = fileSize(part);
  let res = await httpGet(url, have);
  if (res === null) { fs.rmSync(part, { force: true }); have = 0; res = await httpGet(url, 0); }
  const resumed = res.statusCode === 206 && have > 0;
  if (!resumed) have = 0;                                  // server ignored Range: start the file again
  const total = (Number(res.headers['content-length']) || 0) + have;
  let got = have;
  const counter = new Transform({
    transform(chunk, _enc, cb) {
      if (isCancelled && isCancelled()) return cb(new Error('cancelled'));
      got += chunk.length; if (onProgress) onProgress(got, total); cb(null, chunk);
    },
  });
  await pipeline(res, counter, fs.createWriteStream(part, { flags: resumed ? 'a' : 'w' }));
  const name = path.basename(dest);
  if (size && fileSize(part) !== size) throw new Error(`${name} is incomplete (${fileSize(part)} of ${size} bytes). Press Retry to continue the download.`);
  if (sha256 && (await sha256File(part)) !== sha256) {
    fs.rmSync(part, { force: true });
    throw new Error(`${name} failed its checksum and was deleted. Press Retry to download it again.`);
  }
  fs.renameSync(part, dest);
}

// Git Bash ships a GNU tar that reads 'C:' as a host name; Windows 10+ bsdtar (System32) reads zip files.
const WIN_TAR = path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe');
const MB = (n) => (n / 1e6).toFixed(n >= 1e8 ? 0 : 1);

// Builds the setup controller. appRoot is the folder that holds ml/ (the installed app folder, or a checkout in tests).
function createEngine({ appRoot, onReady = () => {} }) {
  const P = paths();
  const log = (msg) => {
    try { fs.mkdirSync(P.dir, { recursive: true }); fs.appendFileSync(P.log, `${new Date().toISOString()} ${msg}\n`); } catch {}
    console.log(msg);
  };
  const steps = STEPS.map((s) => ({ ...s, state: 'pending', percent: null, detail: '', seconds: null }));
  const byId = (id) => steps.find((s) => s.id === id);
  const env = {
    ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1',
    PIP_NO_INPUT: '1', PIP_DISABLE_PIP_VERSION_CHECK: '1', LIP_PRETRAINED_DIR: P.pretrained, FFMPEG: P.ffmpeg,
  };
  delete env.PYTHONHOME; delete env.PYTHONPATH; delete env.LIP_ENGINE_PY;
  let running = false, failed = false, cancelled = false, child = null, message = '', error = '';
  const isCancelled = () => cancelled;

  // Runs a child process we started (never by image name). Resolves with stdout; rejects with the last output lines.
  function runProc(cmd, args, { cwd, onLine, okCodes = [0] } = {}) {
    return new Promise((resolve, reject) => {
      if (cancelled) return reject(new Error('cancelled'));
      const c = spawn(cmd, args, { cwd, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
      child = c;
      let stdout = '';
      const tail = [];
      const onData = (buf) => {
        for (const raw of buf.toString('utf8').split(/\r?\n|\r/)) {
          const line = raw.trimEnd(); if (!line) continue;
          tail.push(line); if (tail.length > 60) tail.shift();
          log('  ' + line.slice(0, 400));
          if (onLine) onLine(line);
        }
      };
      c.stdout.on('data', (b) => { stdout += b.toString('utf8'); onData(b); });
      c.stderr.on('data', onData);
      c.on('error', (e) => { child = null; reject(e); });
      c.on('close', (code) => {
        child = null;
        if (okCodes.includes(code)) return resolve(stdout);
        reject(new Error(`${path.basename(cmd)} stopped with code ${code}. Last output: ${tail.slice(-5).join(' | ').slice(0, 500)}`));
      });
    });
  }
  // The embeddable Python ignores the script's own folder on sys.path, so ml scripts run through runpy with it added.
  const runScript = (script, args, opts = {}) => runProc(P.py, ['-c', 'import sys,runpy;sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name="__main__")',
    path.dirname(script), script, ...args], opts);
  // Like runProc but never rejects: used for quick "is this already installed?" probes.
  const probe = (args) => new Promise((resolve) => {
    try {
      const c = spawn(P.py, args, { env, windowsHide: true, stdio: 'ignore' });
      c.on('error', () => resolve(false));
      c.on('close', (code) => resolve(code === 0));
    } catch { resolve(false); }
  });

  const setStep = (id, patch) => Object.assign(byId(id), patch);
  // Per-file download progress, combined into one percentage for the step when the sizes are known.
  function tracker(stepId) {
    const got = {}, tot = {};
    return (key, g, t, label) => {
      got[key] = g; if (t) tot[key] = t;
      const sumT = Object.values(tot).reduce((a, b) => a + b, 0), sumG = Object.keys(tot).reduce((a, k) => a + (got[k] || 0), 0);
      setStep(stepId, { percent: sumT ? Math.min(99, Math.floor((sumG / sumT) * 100)) : null, detail: `${label}: ${MB(g)} of ${t ? MB(t) : '?'} MB` });
    };
  }

  // ---- step definitions: done() says whether the step is already complete; go() does the work
  const stepDefs = {
    python: {
      done: async () => fs.existsSync(P.py) && fs.existsSync(P.pth) && /^import site\s*$/m.test(fs.readFileSync(P.pth, 'utf8')),
      go: async (track) => {
        fs.rmSync(P.pythonDir, { recursive: true, force: true });
        fs.rmSync(P.stamp, { force: true });            // packages live in python\Lib: they go with it
        fs.mkdirSync(P.pythonDir, { recursive: true }); fs.mkdirSync(P.downloads, { recursive: true });
        const zip = path.join(P.downloads, 'python-embed.zip');
        await download(PY_ZIP, zip, { onProgress: (g, t) => track('py', g, t, 'Downloading Python') , isCancelled });
        setStep('python', { detail: 'Unpacking Python', percent: null });
        await runProc(WIN_TAR, ['-xf', zip, '-C', P.pythonDir]);
        const pth = P.pth;
        if (!fs.existsSync(pth)) throw new Error('the Python package has an unexpected layout (python312._pth is missing)');
        fs.writeFileSync(pth, fs.readFileSync(pth, 'utf8').replace(/^[ \t]*#[ \t]*import site[ \t]*(\r?)$/m, 'import site$1'));
        fs.rmSync(zip, { force: true });
        const ver = (await runProc(P.py, ['-c', 'import sys; print(sys.version.split()[0])'])).trim();
        if (!ver.startsWith('3.12')) throw new Error(`expected Python 3.12, got ${ver}`);
        log(`Python ${ver} ready`);
      },
    },
    pip: {
      done: () => probe(['-m', 'pip', '--version']),
      go: async (track) => {
        fs.mkdirSync(P.downloads, { recursive: true });
        const gp = path.join(P.downloads, 'get-pip.py');
        await download(GET_PIP, gp, { onProgress: (g, t) => track('pip', g, t, 'Downloading the installer'), isCancelled });
        setStep('pip', { percent: null, detail: 'Installing pip' });
        await runProc(P.py, [gp, '--no-warn-script-location', '--disable-pip-version-check', '--no-input']);
        fs.rmSync(gp, { force: true });
        if (!(await probe(['-m', 'pip', '--version']))) throw new Error('pip did not install correctly');
      },
    },
    packages: {
      done: () => {
        const key = packageKey();
        try { return JSON.parse(fs.readFileSync(P.stamp, 'utf8')).key === key && fs.existsSync(P.py); } catch { return false; }
      },
      go: async () => {
        const req = path.join(appRoot, 'ml', 'requirements.txt');
        if (!fs.existsSync(req)) throw new Error(`ml\\requirements.txt is missing from the app folder (${req})`);
        const pipLine = (line) => {
          let m = /^Downloading (\S+) \(([\d.]+ [kMG]B)\)/.exec(line);
          if (m) return setStep('packages', { detail: `Downloading ${m[1]} (${m[2]})` });
          m = /^Collecting (\S+)/.exec(line);
          if (m) return setStep('packages', { detail: `Looking at ${m[1]}` });
          if (/^Installing collected packages/.test(line)) setStep('packages', { detail: 'Installing packages' });
        };
        setStep('packages', { percent: null, detail: 'Installing PyTorch (CPU build)' });
        await runProc(P.py, ['-m', 'pip', 'install', '--no-warn-script-location', '--prefer-binary',
          '--index-url', TORCH_INDEX, '--extra-index-url', PYPI, 'torch'], { cwd: appRoot, onLine: pipLine });
        setStep('packages', { detail: 'Installing the other packages' });
        await runProc(P.py, ['-m', 'pip', 'install', '--no-warn-script-location', '--prefer-binary', '-r', req],
          { cwd: appRoot, onLine: pipLine });
        fs.mkdirSync(P.state, { recursive: true });
        fs.writeFileSync(P.stamp, JSON.stringify({ key: packageKey(), done: new Date().toISOString() }));
      },
    },
    models: {
      done: () => MODELS.every((m) => { const n = fileSize(path.join(P.pretrained, m.name)); return n > 0 && (!m.size || n === m.size); })
        && fs.existsSync(P.ffmpeg) && fs.existsSync(P.ffprobe) && fs.existsSync(path.join(P.pretrained, 'lipread_enc.onnx')),
      go: async (track) => {
        fs.mkdirSync(P.pretrained, { recursive: true }); fs.mkdirSync(P.downloads, { recursive: true });
        for (const m of MODELS) {
          const dest = path.join(P.pretrained, m.name);
          if (fileSize(dest) === (m.size || -1) && m.size) continue;
          await download(m.url, dest, { size: m.size, sha256: m.sha256, isCancelled, onProgress: (g, t) => track(m.name, g, t || m.size, 'Downloading the models') });
        }
        if (!(fs.existsSync(P.ffmpeg) && fs.existsSync(P.ffprobe))) {
          const zip = path.join(P.downloads, 'ffmpeg.zip');
          await download(FFMPEG_ZIP, zip, { isCancelled, onProgress: (g, t) => track('ffmpeg', g, t, 'Downloading ffmpeg') });
          setStep('models', { percent: null, detail: 'Unpacking ffmpeg' });
          const code = 'import zipfile,os,sys;z=zipfile.ZipFile(sys.argv[1]);d=sys.argv[2];os.makedirs(d,exist_ok=True);'
            + 'n=[x for x in z.namelist() if x.endswith(("/bin/ffmpeg.exe","/bin/ffprobe.exe"))];'
            + '[open(os.path.join(d,os.path.basename(x)),"wb").write(z.read(x)) for x in n];print(len(n));sys.exit(0 if len(n)==2 else 1)';
          await runProc(P.py, ['-c', code, zip, P.bin]);
          fs.rmSync(zip, { force: true });
        }
        // Converts the downloaded model (adds the feature output). Files are already present, so it only verifies and patches.
        setStep('models', { percent: null, detail: 'Preparing the model' });
        await runScript(path.join(appRoot, 'ml', 'export_onnx.py'), ['--download'], { cwd: path.join(appRoot, 'ml') });
      },
    },
    check: {
      done: () => false,
      go: async () => {
        setStep('check', { detail: 'Running the health check' });
        // First run only: record the SHA-256 of the downloaded model files (trust on first use). doctor.py then checks them
        // against the upstream facts it stores, so a damaged or swapped download still fails the check.
        if (!fs.existsSync(path.join(P.pretrained, '..', 'checksums.json'))) await runScript(path.join(appRoot, 'ml', 'doctor.py'), ['--update-checksums'], { cwd: appRoot });
        // doctor.py exits 1 when a check fails but still prints its report, so exit code 1 is read, not thrown.
        const out = await runScript(path.join(appRoot, 'ml', 'doctor.py'), ['--json', '--quick'], { cwd: appRoot, okCodes: [0, 1] });
        const report = parseDoctor(out);
        const fails = report.checks.filter((c) => c.status === 'fail' && !IGNORED_DOCTOR.has(c.id));
        if (fails.length) throw new Error(fails.map((c) => `${c.title}: ${c.detail}`).join(' | ').slice(0, 600));
        fs.writeFileSync(P.ready, JSON.stringify({ version: ENGINE_VERSION, python: PY_VERSION, finished: new Date().toISOString(),
          doctor: { ok: report.ok, checks: report.checks.length, ignored: [...IGNORED_DOCTOR] } }, null, 1));
      },
    },
  };
  // doctor.py checks for an ml\.venv folder (the development layout). The installed engine has none, so that check is skipped here.
  const IGNORED_DOCTOR = new Set(['venv']);
  function packageKey() {
    const req = path.join(appRoot, 'ml', 'requirements.txt');
    let text = ''; try { text = fs.readFileSync(req, 'utf8'); } catch {}
    return crypto.createHash('sha256').update(text + '|' + ENGINE_VERSION + '|' + TORCH_INDEX + '|' + PY_VERSION).digest('hex');
  }
  function parseDoctor(out) {
    const text = String(out || '').trim();
    let obj = null;
    try { obj = JSON.parse(text); } catch {
      const line = text.split(/\r?\n/).reverse().find((l) => l.trim().startsWith('{'));
      try { obj = line && JSON.parse(line); } catch {}
    }
    if (!obj || !Array.isArray(obj.checks)) throw new Error('the health check did not return a report');
    return obj;
  }

  async function run() {
    const t0 = Date.now();
    log(`--- engine setup start (engine ${ENGINE_VERSION}, app folder ${appRoot})`);
    try {
      for (const def of STEPS) {
        const s = byId(def.id), d = stepDefs[def.id];
        const st0 = Date.now();
        setStep(def.id, { state: 'running', percent: null, detail: 'Checking', seconds: null });
        if (await d.done()) { setStep(def.id, { state: 'done', detail: 'Already done', percent: 100 }); continue; }
        const track = tracker(def.id);
        log(`step ${def.id}: start`);
        setStep(def.id, { detail: 'Starting' });
        await d.go(track);
        setStep(def.id, { state: 'done', percent: 100, detail: 'Done', seconds: Math.round((Date.now() - st0) / 1000) });
        log(`step ${def.id}: done in ${Math.round((Date.now() - st0) / 1000)} s`);
      }
      message = 'The lip-reading engine is ready.';
      log(`--- engine setup finished in ${Math.round((Date.now() - t0) / 1000)} s`);
      onReady(P);
    } catch (e) {
      failed = true;
      const cur = steps.find((s) => s.state === 'running');
      if (cur) setStep(cur.id, { state: 'failed', detail: 'Stopped' });
      error = cancelled ? 'Setup was stopped.' : (e.message || String(e));
      message = cur ? `${cur.title} did not finish.` : 'Setup did not finish.';
      log(`ERROR ${message} ${error}`);
    } finally {
      running = false;
    }
  }

  function start() {
    if (running || isReady()) return status();
    running = true; failed = false; cancelled = false; error = ''; message = 'Setting up the engine.';
    for (const s of steps) Object.assign(s, { state: 'pending', percent: null, detail: '', seconds: null });
    run();
    return status();
  }
  function stop() {
    cancelled = true;
    if (child && child.pid) { try { spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, timeout: 5000 }); } catch {} }
  }
  function status() {
    const ready = isReady();
    return {
      ready, running: running && !ready, failed: failed && !ready, message: ready ? 'The lip-reading engine is ready.' : (message || 'Lip Recorder needs to set up its lip-reading engine once.'),
      error, dir: P.dir, version: ENGINE_VERSION, python: PY_VERSION,
      steps: steps.map(({ id, title, note, state, percent, detail, seconds }) => ({ id, title, note, state, percent, detail, seconds })),
    };
  }
  return { status, start, stop, paths: P };
}

module.exports = { ENGINE_VERSION, STEPS, engineDir, paths, isReady, createEngine };
