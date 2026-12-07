/* Shared: theme, sidebar nav + profile switcher, first-run redirect, toasts (with Undo), storage, api helper. Loaded in <head>. */
(function () {
  'use strict';
  var KEY = 'axl.theme', root = document.documentElement;
  function getT() { try { return localStorage.getItem(KEY) || ''; } catch (e) { return ''; } }
  function applyT(t) { if (t) root.setAttribute('data-theme', t); else root.removeAttribute('data-theme'); }
  applyT(getT());
  var isDark = function () { var t = getT(); return t ? t === 'dark' : !matchMedia('(prefers-color-scheme: light)').matches; };
  root.classList.add('booting');
  setTimeout(function () { root.classList.remove('booting'); }, 1500);

  var I = {
    train: '<circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3"/>',
    record: '<rect x="3" y="6" width="13" height="12" rx="3"/><path d="m16 10 5-3v10l-5-3"/>',
    inbox: '<path d="M4 13 6.5 5.5A2 2 0 0 1 8.4 4h7.2a2 2 0 0 1 1.9 1.5L20 13v5a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z"/><path d="M4 13h4l1.5 2.5h5L16 13h4"/>',
    review: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
    model: '<path d="M12 3 3 8l9 5 9-5z"/><path d="m3 13 9 5 9-5M3 17.5l9 5 9-5" opacity=".0"/><path d="m3 12.5 9 5 9-5"/>',
    live: '<path d="M4 12h2M8 7v10M12 4v16M16 8v8M20 12h0"/>',
    ai: '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M18.5 15.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    moon: '<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/>'
  };
  var svg = function (k) { return '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true">' + I[k] + '</svg>'; };
  var ADV = [['inbox', 'Transcribe a video', '/inbox.html', ['/inbox.html']], ['review', 'Check labels', '/review.html', ['/review.html']], ['ai', 'Ask your AI', '/ai.html', ['/ai.html']]];
  var ITEMS = [['train', 'Train', '/train.html', ['/', '/train.html']], ['record', 'Record', '/index.html', ['/index.html']],
    ['live', 'Live', '/live.html', ['/live.html']], ['model', 'Model', '/model.html', ['/model.html']]];
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };

  var api = async function (path, o) {
    o = o || {}; var init = { method: o.method || 'GET', headers: {} };
    if (o.json !== undefined) { init.body = JSON.stringify(o.json); init.headers['Content-Type'] = 'application/json'; }
    else if (o.body !== undefined) { init.body = o.body; init.headers['Content-Type'] = 'application/octet-stream'; }
    var r; try { r = await fetch(path, init); } catch (e) { throw new Error('server unreachable'); }
    var ct = r.headers.get('content-type') || '', b = null;
    if (ct.indexOf('json') >= 0) { try { b = await r.json(); } catch (e) {} }
    if (!r.ok) throw new Error((b && b.error) || ('HTTP ' + r.status));
    return b;
  };

  var onboarding = location.pathname === '/onboarding.html';
  var ready = api('/api/profile').then(function (info) {
    if (info.firstRun && !onboarding) { location.replace('/onboarding.html'); return info; }
    root.classList.remove('booting'); return info;
  }, function () { root.classList.remove('booting'); return { firstRun: false, active: null, profiles: [], personal: [], offline: true }; });

  function build() {
    var nav = document.getElementById('nav'); if (!nav) return;
    var p = location.pathname, h = '<div class="brand"><img src="/logo.svg" alt=""><span>Lip Recorder</span></div>';
    ITEMS.forEach(function (it) {
      var on = it[3].indexOf(p) >= 0;
      h += '<a class="nav-i" href="' + it[2] + '"' + (on ? ' aria-current="page"' : '') + '>' + svg(it[0]) + '<span>' + it[1] + '</span></a>';
    });
    var advOn = ADV.some(function (it) { return it[3].indexOf(p) >= 0; });
    h += '<details class="nav-adv"' + (advOn ? ' open' : '') + '><summary>More tools</summary>';
    ADV.forEach(function (it) { h += '<a class="nav-i" href="' + it[2] + '"' + (it[3].indexOf(p) >= 0 ? ' aria-current="page"' : '') + '>' + svg(it[0]) + '<span>' + it[1] + '</span></a>'; });
    h += '</details>';
    h += '<div class="nav-sp"></div><div class="nav-foot"><label>Profile<span class="row2"><select id="profSel" aria-label="Active profile"></select>' +
      '<button class="icon-btn quiet" id="themeBtn" title="Toggle light or dark theme" aria-label="Toggle light or dark theme"></button></span></label><span class="chip" id="modelChip" aria-live="polite">Model: checking</span><span class="meta">v0.2.0 &middot; data stays on this PC</span></div>';
    nav.innerHTML = h;
    var b = document.getElementById('themeBtn');
    var paint = function () { b.innerHTML = svg(isDark() ? 'sun' : 'moon'); };
    b.onclick = function () { var t = isDark() ? 'light' : 'dark'; try { localStorage.setItem(KEY, t); } catch (e) {} applyT(t); paint(); window.dispatchEvent(new Event('themechange')); };
    paint();
    ready.then(function (info) {
      var mc = document.getElementById('modelChip'); if (mc) { mc.textContent = info.model_ready ? 'Model ready' : 'No model yet'; mc.className = 'chip ' + (info.model_ready ? 'done' : 'new'); }
      var sel = document.getElementById('profSel'); if (!sel) return;
      var act = info.active && info.active.slug, o = '';
      (info.profiles || []).forEach(function (q) { o += '<option value="' + esc(q.slug) + '"' + (q.slug === act ? ' selected' : '') + '>' + esc(q.name) + '</option>'; });
      o += '<option value="__new">New profile...</option>'; sel.innerHTML = o;
      sel.onchange = async function () {
        if (sel.value === '__new') { location.href = '/onboarding.html?new=1'; return; }
        try { await api('/api/profiles/activate', { method: 'POST', json: { slug: sel.value } }); location.reload(); }
        catch (e) { toast('Could not switch profile: ' + e.message, 'err'); sel.value = act; }
      };
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', build); else build();

  function toast(msg, kind, ms, action) {
    var box = document.getElementById('toasts');
    if (!box) { box = document.createElement('div'); box.id = 'toasts'; box.setAttribute('role', 'status'); box.setAttribute('aria-live', 'polite'); document.body.appendChild(box); }
    var d = document.createElement('div'); d.className = 'toast ' + (kind || ''); var t = document.createElement('span'); t.textContent = msg; d.appendChild(t);
    var gone = function () { d.classList.add('out'); setTimeout(function () { d.remove(); }, 220); };
    if (action) { var b = document.createElement('button'); b.textContent = action.label; b.onclick = function () { gone(); action.fn(); }; d.appendChild(b); }
    box.appendChild(d); setTimeout(gone, action ? Math.max(ms || 0, 8000) : (ms || 4500));
  }
  var store = {
    get: function (k, d) { try { var v = localStorage.getItem('axl.' + k); return v === null ? d : v; } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem('axl.' + k, v); } catch (e) {} }
  };
  var fmt = function (s) { s = Math.max(0, Math.round(s)); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); };

  /* dialogs: focus moves in (native) and returns to the trigger on close */
  var show = HTMLDialogElement.prototype.showModal;
  HTMLDialogElement.prototype.showModal = function () {
    var from = document.activeElement, d = this;
    d.addEventListener('close', function () { if (from && from.focus && document.contains(from)) from.focus(); }, { once: true });
    show.call(d);
  };
  window.AX = { toast: toast, store: store, api: api, fmt: fmt, ready: ready, icon: svg, esc: esc };
})();
/* large title -> compact sticky header: observe .hero inside the scrolling .page */
document.addEventListener('DOMContentLoaded', function () {
  var top = document.querySelector('.top'), hero = document.querySelector('.hero'), page = document.querySelector('.page');
  if (!top) return;
  if (!hero) { top.classList.add('always'); return; }
  new IntersectionObserver(function (e) { top.classList.toggle('scrolled', !e[0].isIntersecting); }, { root: page, threshold: 0, rootMargin: '-60px 0px 0px 0px' }).observe(hero);
});
/* helper: call fn when el scrolls into view (infinite scroll) */
window.AX.more = function (el, root, fn) {
  var io = new IntersectionObserver(function (e) { if (e[0].isIntersecting) fn(); }, { root: root || null, rootMargin: '200px' }); io.observe(el); return io;
};
/* update banner and "Check for updates" line (public/update.js, backed by /api/update/*) */
if (location.pathname !== '/onboarding.html') { var updS = document.createElement('script'); updS.src = '/update.js'; document.head.appendChild(updS); }
