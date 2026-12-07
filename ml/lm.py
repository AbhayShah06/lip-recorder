"""CTC prefix beam search (characters) with a word-bigram LM + hotword boosts. Pure numpy, no kenlm.

Build:  lm = WordLM.build(train_texts, hotwords=load_hotwords())
Decode: res = beam_decode(logp, lm)   # logp [T, len(VOCAB)] log-probs (blank=0)
Hotwords: ml/vocab/hotwords.txt (one word/phrase per line).
"""
import math
from collections import defaultdict
import numpy as np
from common import ML, VOCAB, DATA_ROOT, norm_text

HOTFILE = ML / "vocab" / "hotwords.txt"
SPACE = VOCAB.index(" ")


def hotwords_path():
    """The active profile's hotwords.txt (LIP_PROFILE_DIR, or the app root for the default profile) wins over the shared file."""
    p = DATA_ROOT / "hotwords.txt"
    return p if p.exists() else HOTFILE


def load_hotwords(path=None):
    path = path or hotwords_path()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [norm_text(l) for l in lines if l.strip() and not l.lstrip().startswith("#") and norm_text(l)]


class WordLM:
    def __init__(self, uni, bi, hot_words, hot_bi, prefixes):
        self.uni, self.bi = uni, bi
        self.hot_words, self.hot_bi = set(hot_words), set(hot_bi)
        self.prefixes = prefixes
        self.hot_floor = 1        # a hotword counts as at least one training occurrence (a rare word), never as unseen
        self.total = sum(uni.values()) + 1
        self.V = len(uni) + 1

    @classmethod
    def build(cls, texts, hotwords=()):
        uni, bi = defaultdict(int), defaultdict(int)
        for t in texts:
            w = ["<s>"] + norm_text(t).split()
            for a, b in zip(w, w[1:]):
                uni[b] += 1; bi[(a, b)] += 1
        hw, hb = set(), set()
        for h in hotwords:
            ws = norm_text(h).split()
            hw.update(ws)
            for a, b in zip(["<s>"] + ws, ws):
                hb.add((a, b))
            for w in ws:
                uni[w] += 0  # make known
        return cls(dict(uni), dict(bi), hw, hb, cls._prefixes(set(uni) | hw))

    @staticmethod
    def _prefixes(words):
        return {w[:i] for w in words for i in range(1, len(w) + 1)}

    def to_dict(self):
        return {"uni": self.uni, "bi": [[a, b, n] for (a, b), n in self.bi.items()],
                "hot_words": sorted(self.hot_words), "hot_bi": [list(x) for x in self.hot_bi]}

    @classmethod
    def from_dict(cls, d, hotwords=None):
        hw = d["hot_words"]; hb = [tuple(x) for x in d["hot_bi"]]
        lm = cls(d["uni"], {(a, b): n for a, b, n in d["bi"]}, hw, hb, cls._prefixes(set(d["uni"]) | set(hw)))
        if hotwords is not None:   # hotwords.txt edits apply without retraining
            lm.set_hotwords(hotwords)
        return lm

    def set_hotwords(self, hotwords):
        hw, hb = set(), set()
        for h in hotwords:
            ws = norm_text(h).split(); hw.update(ws)
            hb.update(zip(["<s>"] + ws, ws))
        self.hot_words, self.hot_bi = hw, hb
        self.prefixes = self._prefixes(set(self.uni) | hw)

    def score(self, prev, w, hot_boost, oov_pen):
        """log-prob of word w after prev (interpolated bigram/unigram, add-k) + hotword boost."""
        hot = w in self.hot_words
        cu = self.uni.get(w, 0)
        if hot:
            cu = max(cu, self.hot_floor)    # hotwords are known words: not OOV and not rarer than a once-seen word
        u = (cu + 0.1) / (self.total + 0.1 * self.V)
        b = self.bi.get((prev, w), 0)
        if (prev, w) in self.hot_bi:
            b = max(b, self.hot_floor)
        pu = self.uni.get(prev, 0) if prev != "<s>" else self.total
        p = 0.7 * (b / pu if pu else 0.0) + 0.3 * u
        s = math.log(max(p, 1e-9))
        if w not in self.uni and not hot:
            s -= oov_pen
        if w in self.hot_words:
            s += hot_boost
        if (prev, w) in self.hot_bi:
            s += hot_boost
        return s


def _lse(a, b):
    if a == -math.inf: return b
    if b == -math.inf: return a
    m = max(a, b); return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_decode(logp, lm=None, beam=24, alpha=0.5, beta=1.0, hot_boost=0.8, oov_pen=4.0, prune=-8.0):
    """Returns dict(text, conf, words=[{word,start,end,conf}], frames(out-frame units), score).

    alpha: LM weight, beta: per-word bonus. start/end are in model output frames (divide by output fps).
    """
    NEG = -math.inf
    T = logp.shape[0]
    # beams: prefix(tuple of char ids) -> [pb, pnb, lm_score, frames(tuple), probs(tuple)]
    beams = {(): [0.0, NEG, 0.0, (), ()]}
    for t in range(T):
        lp = logp[t]
        cand = [c for c in np.argsort(lp)[::-1][:8] if lp[c] > prune]
        if 0 not in cand: cand.append(0)
        nb = defaultdict(lambda: [NEG, NEG, 0.0, (), ()])
        for pre, (pb, pnb, ls, fr, pr) in beams.items():
            tot = _lse(pb, pnb)
            for c in cand:
                p = float(lp[c])
                if c == 0:
                    e = nb[pre]; e[0] = _lse(e[0], tot + p); e[2:] = [ls, fr, pr]
                    continue
                last = pre[-1] if pre else None
                if c == last:
                    e = nb[pre]; e[1] = _lse(e[1], pnb + p); e[2:] = [ls, fr, pr]       # repeat collapses
                    newp = pb + p
                else:
                    newp = tot + p
                if c == SPACE and (not pre or last == SPACE):
                    continue                                                           # no empty words
                npre = pre + (c,)
                e = nb[npre]
                if e[3] == ():
                    add = 0.0
                    if lm is not None and c == SPACE:
                        words = "".join(VOCAB[i] for i in npre).split(" ")
                        prev = words[-3] if len(words) >= 3 else "<s>"
                        add = alpha * lm.score(prev, words[-2], hot_boost, oov_pen) + beta
                    e[2:] = [ls + add, fr + (t,), pr + (math.exp(p),)]
                e[1] = _lse(e[1], newp)
        beams = dict(sorted(nb.items(), key=lambda kv: -(_lse(kv[1][0], kv[1][1]) + kv[1][2]))[:beam])
    # finalize: score the unfinished last word
    best, bs = (), NEG
    for pre, (pb, pnb, ls, fr, pr) in beams.items():
        s = _lse(pb, pnb) + ls
        if lm is not None and pre and pre[-1] != SPACE:
            words = "".join(VOCAB[i] for i in pre).split(" ")
            prev = words[-2] if len(words) >= 2 else "<s>"
            s += alpha * lm.score(prev, words[-1], hot_boost, oov_pen) + beta
        if s > bs: best, bs = pre, s
    if not best:
        return {"text": "", "confidence": 0.0, "words": [], "score": bs}
    fr, pr = beams[best][3], beams[best][4]
    words, cur = [], None
    for ch, f, p in zip(best, fr, pr):
        if ch == SPACE:
            cur = None; continue
        if cur is None:
            cur = {"word": "", "start": f, "end": f, "ps": []}; words.append(cur)
        cur["word"] += VOCAB[ch]; cur["end"] = f; cur["ps"].append(p)
    for w in words:
        w["conf"] = float(np.mean(w.pop("ps")))
    text = " ".join(w["word"] for w in words)
    conf = float(np.mean([w["conf"] for w in words])) if words else 0.0
    return {"text": text, "confidence": conf, "words": words, "score": bs}


def greedy_decode(logp):
    ids = logp.argmax(-1); out, prev = [], -1
    for i in ids:
        if i != prev and i != 0: out.append(VOCAB[i])
        prev = i
    return norm_text("".join(out))
