/* Update banner and a "Check for updates" line in the sidebar. Talks to /api/update/* (electron/updater.js).
   Loaded by nav.js. Shows the banner only for a newer installer that has been published with a checksum.
   Nothing is installed here: "Open installer" hands the file to Windows, which asks before it installs. */
(function () {
  'use strict';
  if (window.AXUPD || !window.AX || location.pathname === '/onboarding.html') return;
  window.AXUPD = true;
  var AX = window.AX, state = null, askedByUser = false, bannerDismissKey = 'update.dismissed';

  var css = '#upd-banner{position:fixed;right:var(--s5);bottom:var(--s5);z-index:98;max-width:380px;background:var(--surface2);' +
    'border:1px solid var(--bd2);border-radius:var(--r2);padding:var(--s4);box-shadow:0 8px 24px rgba(0,0,0,.25);color:var(--tx);font-size:var(--fs-m)}' +
    '#upd-banner h2{margin:0 0 var(--s1);font-size:var(--fs-m);font-weight:600}' +
    '#upd-banner p{margin:0 0 var(--s3);color:var(--mu);font-size:var(--fs-s)}' +
    '#upd-banner .row{display:flex;gap:var(--s2);flex-wrap:wrap;justify-content:flex-end}' +
    '#upd-banner .err{color:var(--tx);margin-top:var(--s2)}' +
    '#upd-line{display:flex;align-items:center;justify-content:space-between;gap:var(--s2);flex-wrap:wrap}' +
    '#upd-line .txt{color:var(--mu);font-size:var(--fs-s)}' +
    '#upd-line button{min-height:28px;padding:var(--s1) var(--s2);font-size:var(--fs-s)}';
  var st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);

  function dismissed(v) { return AX.store.get(bannerDismissKey, '') === v; }
  function dismiss(v) { AX.store.set(bannerDismissKey, v); }
  function msg(t) { return document.createTextNode(t); }

  // The local server is the only thing that talks to GitHub. A failed poll stays quiet unless the user asked for a check.
  function call(method, path) {
    return AX.api(path, { method: method }).then(function (s) { state = s; render(); return s; }, function (e) {
      if (askedByUser) { state = Object.assign({}, state || {}, { checkError: 'Could not reach the app: ' + (e && e.message || 'unknown error') }); render(); }
    });
  }
  function status() { return call('GET', '/api/update/status'); }
  function checkNow() { askedByUser = true; return call('POST', '/api/update/check'); }
  function download() { return call('POST', '/api/update/download'); }
  function openInstaller() { return call('POST', '/api/update/open'); }

  function renderBanner() {
    var box = document.getElementById('upd-banner');
    var L = state && state.latest;
    if (!L || dismissed(L.version)) { if (box) box.remove(); return; }
    if (!box) { box = document.createElement('div'); box.id = 'upd-banner'; box.setAttribute('role', 'status'); document.body.appendChild(box); }
    box.textContent = '';
    var h = document.createElement('h2'), p = document.createElement('p'), row = document.createElement('div');
    row.className = 'row';
    var later = document.createElement('button'); later.className = 'quiet'; later.textContent = 'Later';
    later.onclick = function () { dismiss(L.version); renderBanner(); };
    h.appendChild(msg('Lip Recorder ' + L.version + ' is available'));
    if (state.ready) {
      p.textContent = 'The installer is downloaded and its checksum matches. Opening it starts the Windows installer, which asks before it changes anything. Your recordings are not touched.';
      var go = document.createElement('button'); go.className = 'primary'; go.textContent = 'Open installer';
      go.onclick = function () { openInstaller(); };
      row.appendChild(later); row.appendChild(go);
    } else if (state.downloading) {
      var got = state.downloading.received, tot = state.downloading.total;
      p.textContent = 'Downloading' + (tot ? ' ' + Math.round(100 * got / tot) + '%' : '') + '. You can keep working.';
      row.appendChild(later);
      setTimeout(function () { status(); }, 1000);
    } else {
      p.textContent = 'You have ' + state.current + '. The installer is downloaded from GitHub and checked against its published SHA-256 before anything runs.';
      var dl = document.createElement('button'); dl.className = 'primary'; dl.textContent = 'Download';
      dl.onclick = function () { download(); };
      row.appendChild(later); row.appendChild(dl);
    }
    box.appendChild(h); box.appendChild(p); box.appendChild(row);
    if (state.error) { var e = document.createElement('p'); e.className = 'err'; e.textContent = state.error; box.appendChild(e); }
  }
  // Check errors only show in the sidebar, and only after the user pressed "Check for updates".

  function renderLine() {
    var foot = document.querySelector('.nav-foot'); if (!foot) return;
    var line = document.getElementById('upd-line');
    if (!line) {
      line = document.createElement('div'); line.id = 'upd-line';
      var txt = document.createElement('span'); txt.className = 'txt'; txt.id = 'upd-txt';
      var b = document.createElement('button'); b.className = 'quiet'; b.textContent = 'Check for updates'; b.id = 'upd-btn';
      b.onclick = function () { checkNow(); };
      line.appendChild(txt); line.appendChild(b);
      foot.insertBefore(line, foot.firstChild);
    }
    var t = document.getElementById('upd-txt'), btn = document.getElementById('upd-btn');
    var s = state || {}, L = s.latest;
    btn.disabled = !!s.checking;
    var text;
    if (s.checking) text = 'Checking for updates...';
    else if (L && s.ready) text = 'Update ' + L.version + ' is ready to open';
    else if (L) text = 'Update ' + L.version + ' is available';
    else if (askedByUser && s.checkError) text = s.checkError;
    else if (askedByUser && s.upToDate) text = 'Up to date';
    else text = '';
    t.textContent = text;
  }

  function render() { renderBanner(); renderLine(); }

  function start() {
    render();
    status();
    document.addEventListener('visibilitychange', function () { if (!document.hidden) status(); });
    setInterval(function () { status(); }, 30 * 60 * 1000);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
