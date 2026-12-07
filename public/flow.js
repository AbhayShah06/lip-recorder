/* Train helpers that need no DOM, so they can be unit-tested. */
(function (root) {
  'use strict';
  // Auto-finish: end a take after `still` s of stillness, but only once motion has been seen for `motionMin` s and the take is `minTake` s long.
  // step(t, diff) is called a few times per second with the seconds since the take began and the mean frame difference. Returns true to finish.
  function autoFinish(o) {
    o = Object.assign({ thresh: 2.0, still: 1.2, motionMin: 0.4, minTake: 1.2 }, o || {});
    var last = null, motion = 0, lastMove = null;
    return { step: function (t, diff) {
      var dt = last === null ? 0 : Math.max(0, t - last); last = t;
      if (diff > o.thresh) { motion += dt || 0.2; lastMove = t; return false; }
      if (motion < o.motionMin || lastMove === null) return false;
      return t >= o.minTake && t - lastMove >= o.still;
    }, motion: function () { return motion; } };
  }
  // Keep the saved order, drop phrases that no longer exist, insert unseen personal phrases right after the current one, append unseen generic ones.
  // saved: [{text,yours}], pos: index of the current phrase in saved. Returns {entries, pos, inserted} (pos = same phrase as before).
  function reconcile(saved, pos, generic, personal) {
    var G = new Set(generic), P = new Set(personal), seen = new Set(), kept = [], cur = -1, curKept = false;
    saved.forEach(function (e, i) {
      var k = (e.yours ? 'y' : 'g') + e.text, ok = (e.yours ? P.has(e.text) : G.has(e.text)) && !seen.has(k);
      if (ok) { seen.add(k); kept.push({ text: e.text, yours: !!e.yours }); if (cur < 0 && i >= pos) { cur = kept.length - 1; curKept = i === pos; } }
    });
    if (cur < 0) { cur = Math.max(0, kept.length - 1); curKept = false; }
    var ins = personal.filter(function (t) { return !seen.has('y' + t); }).map(function (t) { return { text: t, yours: true }; });
    var at = curKept ? cur + 1 : cur;
    kept.splice.apply(kept, [at, 0].concat(ins));
    generic.forEach(function (t) { if (!seen.has('g' + t)) { seen.add('g' + t); kept.push({ text: t, yours: false }); } });
    return { entries: kept, pos: curKept ? cur : cur + ins.length, inserted: ins.length };
  }
  var api = { autoFinish: autoFinish, reconcile: reconcile };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.AXFlow = api;
})(typeof window !== 'undefined' ? window : globalThis);
