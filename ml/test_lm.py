"""Run: .venv/Scripts/python.exe test_lm.py  (from ml/). Hotwords must be decodable, never OOV-penalised, with a small boost."""
import numpy as np
from lm import WordLM, beam_decode
from common import VOCAB

TEXTS = ["open the project folder", "send the report today", "open the report", "call the team about the project"]
HOT, BOOST, OOV = 0.8, 0.8, 4.0


def test_oov_hotword_not_worse_than_rare_word():
    lm = WordLM.build(TEXTS)                       # "folder" appears once = a rare word
    lm.set_hotwords(["zebrafish", "Pied Piper"])
    rare = lm.score("the", "folder", HOT, OOV)
    for prev, w in [("the", "zebrafish"), ("<s>", "pied"), ("pied", "piper")]:
        s = lm.score(prev, w, HOT, OOV)
        assert s >= rare - 1e-9, (prev, w, s, rare)
    plain = WordLM.build(TEXTS).score("the", "zebrafish", HOT, OOV)   # same word without being a hotword stays penalised
    assert lm.score("the", "zebrafish", HOT, OOV) > plain + 3.0


def test_boost_stays_small():
    lm = WordLM.build(TEXTS); lm.set_hotwords(["project"])
    base = WordLM.build(TEXTS).score("the", "project", 0.0, OOV)
    assert 0 < lm.score("the", "project", HOT, OOV) - base < 1.5


def test_prefixes_and_decodable():
    lm = WordLM.build(TEXTS); lm.set_hotwords(["zebrafish"])
    assert "zebra" in lm.prefixes and "zebrafish" in lm.hot_words
    T = 40; text = "zebrafish"; lp = np.full((T, len(VOCAB)), -9.0)
    for i, ch in enumerate(text):
        for t in range(i * 3, i * 3 + 3):
            lp[t, VOCAB.index(ch)] = -0.05
    for t in range(len(text) * 3, T):
        lp[t, 0] = -0.01
    assert beam_decode(lp, lm)["text"] == "zebrafish"


if __name__ == "__main__":
    test_oov_hotword_not_worse_than_rare_word(); test_boost_stays_small(); test_prefixes_and_decodable(); print("lm tests pass")
