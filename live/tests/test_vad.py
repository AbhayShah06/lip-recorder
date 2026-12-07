import numpy as np

from vad import PhraseVAD, compute_threshold

DT = 1 / 30


def run(signal, **kw):
    v = PhraseVAD(threshold=1.0, **kw)
    ev = []
    for i, m in enumerate(signal):
        ev += v.update(i * DT, m)
    return ev


def sig(*parts):
    """parts: (seconds, motion)"""
    out = []
    for secs, m in parts:
        out += [m] * int(round(secs * 30))
    return out


def kinds(ev):
    return [e[0] for e in ev]


def test_phrase_detected_with_times():
    ev = run(sig((1, 0.1), (2, 3.0), (1.5, 0.1)))
    assert kinds(ev) == ["start", "end"]
    assert abs(ev[1][1] - 1.0) < 0.1 and abs(ev[1][2] - 3.0) < 0.1


def test_short_blip_ignored():
    # 0.15 s of motion never reaches the 0.25 s start requirement
    assert run(sig((1, 0.1), (0.15, 3.0), (2, 0.1))) == []


def test_too_short_phrase_discarded():
    # ~0.4 s of motion: starts (>=0.25) but < 0.6 s so discarded
    ev = run(sig((1, 0.1), (0.4, 3.0), (2, 0.1)))
    assert kinds(ev) == ["start", "discard"]


def test_short_pause_does_not_end_phrase():
    ev = run(sig((0.5, 0.1), (1, 3.0), (0.5, 0.1), (1, 3.0), (2, 0.1)))
    assert kinds(ev) == ["start", "end"]


def test_long_pause_splits_phrases():
    ev = run(sig((0.5, 0.1), (1, 3.0), (1.0, 0.1), (1, 3.0), (2, 0.1)))
    assert kinds(ev) == ["start", "end", "start", "end"]


def test_max_length_cut():
    ev = run(sig((0.5, 0.1), (14, 3.0), (2, 0.1)))
    first_end = [e for e in ev if e[0] == "end"][0]
    assert abs((first_end[2] - first_end[1]) - 10.0) < 1e-6


def test_stillness_needed_to_end():
    v = PhraseVAD(threshold=1.0)
    t, ev = 0.0, []
    for m in [3.0] * 30 + [0.1] * 20:  # 0.67 s still < 0.8 s
        ev += v.update(t, m)
        t += DT
    assert kinds(ev) == ["start"]


def test_threshold_separates():
    rng = np.random.default_rng(1)
    thr, ok = compute_threshold(rng.normal(0.5, 0.05, 300), rng.normal(4, 1, 300))
    assert ok and 0.6 < thr < 4
    _, ok2 = compute_threshold([1.0] * 50, [1.0] * 50)
    assert not ok2
