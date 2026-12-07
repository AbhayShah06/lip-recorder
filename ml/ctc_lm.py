"""Prefix-beam CTC decoder over SentencePiece log-probs with a word unigram/bigram LM (+ hotword boost)."""
import math
from collections import defaultdict
import numpy as np

NEG = -1e30
def _lse(a, b):
    if a < b: a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))

class WordLM:
    """Interpolated Kneser-Ney bigram (absolute discounting) with a continuation-count unigram backoff.

    texts          sentences (lowercase, space separated); weight `text_weight` per occurrence
    hotwords       personal vocabulary/phrases: counted `hot_weight` times and boosted by `hot_boost` (log-space)
    extra          more general-English sentences (ml/everyday_phrases.txt), weight `extra_weight`
    P(w|v) = max(c(v,w)-D,0)/c(v) + D*n(v)/c(v) * Pkn(w);   Pkn is mixed with a uniform floor so that every
    in-vocabulary word has mass; unseen words get the flat `oov` log-prob (lip reading often emits partial words).
    """
    def __init__(self, texts, hotwords=(), extra=(), discount=0.75, oov=-9.0, hot_boost=1.0,
                 text_weight=1.0, extra_weight=1.0, hot_weight=1.0, floor=0.02):
        self.bi = defaultdict(float); self.uni = defaultdict(float)
        for corpus, wt in ((texts, text_weight), (extra, extra_weight), (hotwords, hot_weight)):
            for t in corpus:
                ws = ["<s>"] + t.lower().split()
                for x in ws[1:]: self.uni[x] += wt
                for ab in zip(ws[:-1], ws[1:]): self.bi[ab] += wt
        self.hot = {x for h in hotwords for x in h.lower().split()}
        self.hot_phr = {h.lower() for h in hotwords}
        self.ctx = defaultdict(float); self.nfol = defaultdict(int); self.cont = defaultdict(int)
        for (a, b), c in self.bi.items():
            self.ctx[a] += c; self.nfol[a] += 1; self.cont[b] += 1
        self.ncont = sum(self.cont.values()) or 1
        self.V = len(self.uni) + 1
        self.D, self.oov, self.hot_boost, self.floor = discount, oov, hot_boost, floor
        self._cache = {}

    def pkn(self, w):
        return (1 - self.floor) * self.cont.get(w, 0) / self.ncont + self.floor / self.V

    def logp(self, prev, w):
        key = (prev, w); r = self._cache.get(key)
        if r is not None: return r
        if w not in self.uni:
            r = self.oov
        else:
            c, cv = self.bi.get((prev, w), 0.0), self.ctx.get(prev, 0.0)
            if cv > 0:
                p = max(c - self.D, 0.0) / cv + self.D * self.nfol[prev] / cv * self.pkn(w)
            else:
                p = self.pkn(w)
            r = math.log(p) + (self.hot_boost if w in self.hot else 0.0)
        self._cache[key] = r
        return r

def decode(logp, tokens, lm, alpha=0.5, beta=1.0, beam=16, topk=8, prune=-12.0, nbest=False):
    logp = np.asarray(logp, dtype=np.float64); T, V = logp.shape; eos = len(tokens) - 1
    # state: key=tuple ids -> [pb, pnb, words(tuple), cur(str), lmscore]
    beams = {(): [0.0, NEG, (), "", 0.0]}
    def wscore(words, w): return lm.logp(words[-1] if words else "<s>", w) if w else 0.0
    for t in range(T):
        row = logp[t]; cand = [c for c in np.argsort(row)[-topk:] if row[c] > prune]
        new = {}
        def get(key, src_words, cur, lms):
            if key not in new: new[key] = [NEG, NEG, src_words, cur, lms]
            return new[key]
        for key, (pb, pnb, words, cur, lms) in beams.items():
            ptot = _lse(pb, pnb)
            for c in cand:
                p = row[c]
                if c == 0 or c == eos:
                    e = get(key, words, cur, lms); e[0] = _lse(e[0], ptot + p); continue
                last = key[-1] if key else -1
                piece = tokens[c]
                if c == last:
                    e = get(key, words, cur, lms); e[1] = _lse(e[1], pnb + p)   # repeat collapsed
                    ext = pb + p                                               # repeat after blank = new token
                else:
                    ext = ptot + p
                if ext <= NEG: continue
                nw, ncur, nl = words, cur, lms
                if piece.startswith("▁"):
                    if cur: nl = lms + wscore(words, cur.lower()); nw = words + (cur.lower(),)
                    ncur = piece[1:]
                else:
                    ncur = cur + piece
                e = get(key + (c,), nw, ncur, nl); e[1] = _lse(e[1], ext)
        def sc(v): return _lse(v[0], v[1]) + alpha * v[4] + beta * len(v[2])
        beams = dict(sorted(new.items(), key=lambda kv: -sc(kv[1]))[:beam])
    best, bs, allh = None, NEG, []
    for key, (pb, pnb, words, cur, lms) in beams.items():
        l, w = lms, words
        if cur: l += wscore(words, cur.lower()); w = words + (cur.lower(),)
        s = _lse(pb, pnb) + alpha * l + beta * len(w)
        allh.append((" ".join(w), _lse(pb, pnb), l))      # text, acoustic log-prob, word-LM log-prob
        if s > bs: bs, best = s, w
    if nbest:
        seen, out = set(), []
        for t, ac, l in sorted(allh, key=lambda h: -(h[1] + alpha * h[2] + beta * len(h[0].split()))):
            if t not in seen: seen.add(t); out.append((t, ac, l))
        return out
    return " ".join(best or ())


def load_corpus(path):
    """One sentence per line, lowercased letters/apostrophes only; missing file -> []."""
    import re, os
    if not os.path.exists(path): return []
    out = []
    for ln in open(path, encoding="utf-8-sig"):
        ln = re.sub(r"[^a-z0-9' ]+", " ", ln.lower().replace("’", "'")).strip()
        if ln: out.append(" ".join(ln.split()))
    return out


class PhraseBank:
    """Known phrases (your practice sentences + approved clip texts). snap(): if one of them fits the video almost as well as the
    free decode, return it instead (repeat phrases come out nearly exact). Margin is in CTC nats per token; see ml/exp_snap.py."""
    CHUNK = 128

    def __init__(self, phrases, encfn):
        import torch
        self.torch = torch
        seen, self.texts, self.ids = set(), [], []
        for p in phrases:
            p = " ".join(str(p).lower().split())
            t = encfn(p) if p else []
            if p and t and p not in seen:
                seen.add(p); self.texts.append(p); self.ids.append(t)
        self.encfn = encfn
        self.used = sorted({0} | {x for t in self.ids for x in t})
        rm = {t: i for i, t in enumerate(self.used)}
        self.tg = [[rm[x] for x in t] for t in self.ids]
        self.rm = rm

    def __len__(self):
        return len(self.texts)

    def _nll(self, lp, tgs):
        torch = self.torch; T = lp.shape[0]; out = [float("inf")] * len(tgs)
        for s in range(0, len(tgs), self.CHUNK):
            idx = [i for i in range(s, min(len(tgs), s + self.CHUNK)) if 0 < len(tgs[i]) <= T]
            if not idx: continue
            tl = torch.tensor([len(tgs[i]) for i in idx]); tt = torch.zeros(len(idx), int(tl.max()), dtype=torch.long)
            for r, i in enumerate(idx): tt[r, :len(tgs[i])] = torch.tensor(tgs[i])
            loss = torch.nn.functional.ctc_loss(lp[:, None].expand(T, len(idx), lp.shape[1]), tt, torch.full((len(idx),), T), tl,
                                                blank=0, reduction="none", zero_infinity=True)
            for r, i in enumerate(idx):
                out[i] = float(loss[r]) / len(tgs[i]) if float(loss[r]) > 0 else float("inf")
        return out

    def snap(self, logp, free_text, margin):
        """logp: [T,V] log-probs (numpy or tensor). Returns the bank phrase or None."""
        if not self.texts or margin is None or margin <= -9:
            return None
        torch = self.torch
        lp = torch.as_tensor(logp, dtype=torch.float32)[:, self.used]
        ft = [self.rm[x] for x in self.encfn(free_text) if x in self.rm] if free_text else []
        # free text may use tokens outside the bank's sub-vocab: score it on the full vocab instead
        full = torch.as_tensor(logp, dtype=torch.float32); fi = self.encfn(free_text) if free_text else []
        nf = float("inf")
        if fi and len(fi) <= full.shape[0]:
            nf = float(torch.nn.functional.ctc_loss(full[:, None], torch.tensor([fi]), torch.tensor([full.shape[0]]), torch.tensor([len(fi)]), blank=0, reduction="sum", zero_infinity=True)) / len(fi)
        nb = self._nll(lp, self.tg)
        j = min(range(len(nb)), key=nb.__getitem__)
        if nb[j] == float("inf"):
            return None
        return self.texts[j] if (nb[j] <= nf + margin or nf == float("inf")) and self.texts[j] != free_text.lower() else None


def load_packs(folder):
    """Shared vocabulary packs (ml/vocab/packs/*.txt, same for every user, no personal data). '#T sentence with {}' lines are
    templates; every other line is a term. Each term is expanded with two rotating templates so the decoder knows it in context."""
    import glob, os, re
    out = []
    for fp in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        tpl, terms = [], []
        for ln in open(fp, encoding="utf-8-sig"):
            ln = ln.strip()
            if ln.startswith("#T "): tpl.append(ln[3:].strip())
            elif ln and not ln.startswith("#"): terms.append(ln)
        for i, t in enumerate(terms):
            for k in range(2):
                s = (tpl[(i + k) % len(tpl)].replace("{}", t) if tpl else t)
                s = re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'")).strip()
                if s: out.append(" ".join(s.split()))
    return out
