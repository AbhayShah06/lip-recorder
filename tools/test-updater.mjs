#!/usr/bin/env node
// Unit tests for electron/updater.js. No network: fetch is stubbed and every download lives in a temp folder.
//   node tools/test-updater.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const U = require('../electron/updater.js');

const sha = (buf) => crypto.createHash('sha256').update(buf).digest('hex');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Stubbed GitHub: a release list, plus the bytes served at each asset URL.
function makeStub() {
  const s = { releases: [], files: new Map(), listCalls: 0, fileCalls: 0, listError: null, listStatus: 200 };
  s.fetch = async (url) => {
    if (url === U.RELEASES_URL) {
      s.listCalls++;
      if (s.listError) throw s.listError;
      if (s.listStatus !== 200) return new Response('{}', { status: s.listStatus });
      return new Response(JSON.stringify(s.releases), { status: 200, headers: { 'content-type': 'application/json' } });
    }
    s.fileCalls++;
    const b = s.files.get(url);
    return b ? new Response(b, { status: 200 }) : new Response('not found', { status: 404 });
  };
  return s;
}

// Adds a release to the stub. Options let a test break one rule at a time.
function addRelease(s, version, o = {}) {
  const name = U.installerName(version);
  const bytes = Buffer.from(`installer ${version}`);
  const url = U.ASSET_PREFIX + `v${version}/${name}`;
  s.files.set(url, o.served || bytes);
  const digest = o.digest === undefined ? 'sha256:' + sha(bytes) : o.digest;
  const assets = [];
  if (!o.noAsset) assets.push({ name: o.assetName || name, browser_download_url: o.url || url, size: bytes.length, digest });
  s.releases.push({
    tag_name: o.tag || 'v' + version, draft: !!o.draft, prerelease: !!o.prerelease,
    html_url: `https://github.com/AbhayShah06/lip-recorder/releases/tag/v${version}`, published_at: '2026-12-01T00:00:00Z', assets
  });
}

const tmpDirs = [];
async function newDir() { const d = await fsp.mkdtemp(path.join(os.tmpdir(), 'lr-upd-')); tmpDirs.push(d); return d; }
const clock = { t: 1_800_000_000_000 };

function makeUpdater(s, dir, current = '0.2.0', extra = {}) {
  const calls = { opened: [] };
  const u = U.createUpdater({
    currentVersion: current, downloadDir: dir, fetch: s.fetch, now: () => clock.t,
    openFile: async (f) => { calls.opened.push(f); return ''; }, ...extra
  });
  return { u, calls };
}

async function settle(u) {
  for (let i = 0; i < 2000; i++) { const v = u.view(); if (!v.checking && !v.downloading) return v; await sleep(2); }
  throw new Error('updater did not settle');
}

const tests = [];
const test = (name, fn) => tests.push({ name, fn });

test('newer release is offered', async () => {
  const s = makeStub(); addRelease(s, '0.3.0');
  const { u } = makeUpdater(s, await newDir());
  const v = await u.checkNow();
  assert.equal(v.latest.version, '0.3.0');
  assert.equal(v.upToDate, false);
  assert.equal(v.error, null);
});

test('same version is not offered', async () => {
  const s = makeStub(); addRelease(s, '0.2.0');
  const { u } = makeUpdater(s, await newDir());
  const v = await u.checkNow();
  assert.equal(v.latest, null);
  assert.equal(v.upToDate, true);
  assert.equal(v.error, null);
});

test('older release is not offered', async () => {
  const s = makeStub(); addRelease(s, '0.2.0');
  const { u } = makeUpdater(s, await newDir(), '0.3.0');
  const v = await u.checkNow();
  assert.equal(v.latest, null);
  assert.equal(v.upToDate, true);
});

test('pre-releases: ordering and selection', async () => {
  assert.equal(U.compareVersions('0.3.0-beta.2', '0.3.0'), -1);
  assert.equal(U.compareVersions('0.3.0', '0.3.0-rc.1'), 1);
  assert.equal(U.compareVersions('0.3.0-beta.10', '0.3.0-beta.2'), 1);
  assert.equal(U.compareVersions('0.3.0-alpha', '0.3.0-1'), 1);      // alphanumeric sorts after numeric
  assert.equal(U.compareVersions('0.3.0-beta', '0.3.0-beta.1'), -1); // shorter list sorts first
  assert.equal(U.compareVersions('v0.3.0', '0.3.0'), 0);
  assert.equal(U.compareVersions('nonsense', '0.3.0'), null);

  const s = makeStub();
  addRelease(s, '0.2.1');
  addRelease(s, '0.3.0-beta.2', { prerelease: true });
  addRelease(s, '0.3.0-beta.1', { prerelease: true });
  const { u } = makeUpdater(s, await newDir());
  const v = await u.checkNow();
  assert.equal(v.latest.version, '0.3.0-beta.2');
  assert.equal(v.latest.prerelease, true);

  // A pre-release install is offered the final release of the same version.
  s.releases.length = 0; addRelease(s, '0.3.0');
  const v2 = await makeUpdater(s, await newDir(), '0.3.0-beta.2').u.checkNow();
  assert.equal(v2.latest.version, '0.3.0');
});

test('missing installer asset falls back to the next eligible release', async () => {
  const s = makeStub();
  addRelease(s, '0.3.0');
  addRelease(s, '0.4.0', { noAsset: true });
  const v = await makeUpdater(s, await newDir()).u.checkNow();
  assert.equal(v.latest.version, '0.3.0');
});

test('offline check is quiet: error text, no throw, no offer', async () => {
  const s = makeStub();
  s.listError = new TypeError('fetch failed');
  const { u } = makeUpdater(s, await newDir());
  const v = await u.checkNow();
  assert.match(v.checkError, /Could not reach GitHub/);
  assert.equal(v.error, null, 'a background check failure is not a download error');
  assert.equal(v.latest, null);
  assert.equal(v.checking, false);
});

test('bad digest: installer is discarded and never opened', async () => {
  const s = makeStub();
  const good = Buffer.from('installer 0.3.0');
  addRelease(s, '0.3.0', { served: Buffer.alloc(good.length, 0x58) });   // same size, different bytes
  const dir = await newDir();
  const { u, calls } = makeUpdater(s, dir);
  await u.checkNow();
  u.downloadNow();
  const v = await settle(u);
  assert.match(v.error, /checksum does not match/);
  assert.equal(v.ready, false);
  assert.deepEqual(fs.readdirSync(dir), [], 'no installer or .part file may remain');
  const after = await u.openNow();
  assert.match(after.error, /Nothing has been downloaded/);
  assert.equal(calls.opened.length, 0);
});

test('duplicate check shares one request, and status() is throttled', async () => {
  const s = makeStub(); addRelease(s, '0.3.0');
  const { u } = makeUpdater(s, await newDir());
  await Promise.all([u.checkNow(), u.checkNow(), u.checkNow()]);
  assert.equal(s.listCalls, 1);
  u.maybeCheck();                    // last attempt was just now: no request
  await sleep(10);
  assert.equal(s.listCalls, 1);
  clock.t += 31 * 60 * 1000;         // 31 minutes later: a status poll starts a check
  u.maybeCheck();
  await sleep(10);
  assert.equal(s.listCalls, 2);
  await u.checkNow({ manual: true }); // a manual check always runs
  assert.equal(s.listCalls, 3);
});

test('duplicate download clicks download once', async () => {
  const s = makeStub(); addRelease(s, '0.3.0');
  const dir = await newDir();
  const { u } = makeUpdater(s, dir);
  await u.checkNow();
  u.downloadNow(); u.downloadNow();
  const v = await settle(u);
  assert.equal(s.fileCalls, 1);
  assert.equal(v.ready, true);
});

test('successful download is verified, kept, and opened only on request', async () => {
  const s = makeStub(); addRelease(s, '0.3.0');
  const dir = await newDir();
  const { u, calls } = makeUpdater(s, dir);
  await u.checkNow();
  u.downloadNow();
  const v = await settle(u);
  const file = path.join(dir, 'Lip-Recorder-Setup-0.3.0.exe');
  assert.equal(v.ready, true);
  assert.equal(v.readyVersion, '0.3.0');
  assert.equal(v.error, null);
  assert.equal(fs.existsSync(file), true);
  assert.equal(fs.existsSync(file + '.part'), false);
  assert.equal(calls.opened.length, 0, 'nothing opens before the user clicks');
  const o = await u.openNow();
  assert.equal(o.error, null);
  assert.deepEqual(calls.opened, [file]);
});

test('open before any download is refused', async () => {
  const s = makeStub(); addRelease(s, '0.3.0');
  const { u, calls } = makeUpdater(s, await newDir());
  await u.checkNow();
  const v = await u.openNow();
  assert.match(v.error, /Nothing has been downloaded/);
  assert.equal(calls.opened.length, 0);
});

test('draft, digest-less, and off-repo assets are never offered', async () => {
  const s = makeStub();
  addRelease(s, '0.5.0', { draft: true });
  addRelease(s, '0.4.0', { digest: null });
  addRelease(s, '0.3.5', { url: 'https://example.com/Lip-Recorder-Setup-0.3.5.exe' });
  addRelease(s, '0.3.0');
  const v = await makeUpdater(s, await newDir()).u.checkNow();
  assert.equal(v.latest.version, '0.3.0');
});

test('wrong asset name is not offered', async () => {
  const s = makeStub();
  addRelease(s, '0.3.0', { assetName: 'Lip Recorder Setup 0.3.0.exe' });
  const v = await makeUpdater(s, await newDir()).u.checkNow();
  assert.equal(v.latest, null);
});

test('GitHub rate limit gives a quiet, readable error', async () => {
  const s = makeStub(); s.listStatus = 403;
  const v = await makeUpdater(s, await newDir()).u.checkNow();
  assert.match(v.checkError, /limiting update checks/);
});

test('cleanup removes installed or older installers and stale parts, keeps newer and unrelated files', async () => {
  const dir = await newDir();
  for (const n of ['Lip-Recorder-Setup-0.2.0.exe', 'Lip-Recorder-Setup-0.3.0.exe', 'Lip-Recorder-Setup-0.3.1.exe',
    'Lip-Recorder-Setup-0.3.0.exe.part', 'notes.txt']) fs.writeFileSync(path.join(dir, n), 'x');
  const removed = (await U.removeStale(dir, '0.3.0')).sort();
  assert.deepEqual(removed, ['Lip-Recorder-Setup-0.2.0.exe', 'Lip-Recorder-Setup-0.3.0.exe', 'Lip-Recorder-Setup-0.3.0.exe.part']);
  assert.deepEqual(fs.readdirSync(dir).sort(), ['Lip-Recorder-Setup-0.3.1.exe', 'notes.txt']);
});

test('a verified installer left from an earlier run is reused without downloading again', async () => {
  const s = makeStub(); addRelease(s, '0.3.0');
  const dir = await newDir();
  fs.writeFileSync(path.join(dir, 'Lip-Recorder-Setup-0.3.0.exe'), Buffer.from('installer 0.3.0'));
  const { u } = makeUpdater(s, dir);
  const v = await u.checkNow();
  assert.equal(v.ready, true);
  u.downloadNow();
  await settle(u);
  assert.equal(s.fileCalls, 0);
});

test('routes: status, method checks, unknown paths, and manual check', async () => {
  const s = makeStub(); addRelease(s, '0.3.0');
  const { u } = makeUpdater(s, await newDir());
  const reply = () => { const r = { code: null, body: null, headers: null, writeHead(c, h) { this.code = c; this.headers = h; }, end(b) { this.body = b; } }; return r; };
  const req = (method) => ({ method });
  const url = (p) => new URL('http://127.0.0.1' + p);

  assert.equal(U.handle(u, req('GET'), reply(), url('/api/profile')), false, 'non-update paths are left alone');

  let r = reply();
  assert.equal(U.handle(u, req('POST'), r, url('/api/update/status')), true);
  assert.equal(r.code, 405);

  r = reply();
  assert.equal(U.handle(u, req('GET'), r, url('/api/update/nope')), true);
  assert.equal(r.code, 404);

  r = reply();
  U.handle(u, req('POST'), r, url('/api/update/check'));
  for (let i = 0; i < 500 && r.body === null; i++) await sleep(2);
  assert.equal(r.code, 200);
  const body = JSON.parse(r.body);
  assert.equal(body.latest.version, '0.3.0');
  assert.equal(JSON.stringify(body).includes(os.tmpdir()), false, 'the status payload must not expose local paths');

  u.stop();
});

test('bad current version is rejected', () => {
  assert.throws(() => U.createUpdater({ currentVersion: 'banana', downloadDir: os.tmpdir(), fetch: async () => null }));
});

let pass = 0, fail = 0;
for (const t of tests) {
  try { await t.fn(); pass++; console.log('ok    ' + t.name); }
  catch (e) { fail++; console.log('FAIL  ' + t.name + '\n      ' + (e.message || e).split('\n').join('\n      ')); }
}
for (const d of tmpDirs) await fsp.rm(d, { recursive: true, force: true }).catch(() => {});
console.log(`\n${pass} passed, ${fail} failed`);
process.exitCode = fail ? 1 : 0;
