import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import ctc_lm

def test_lm_fixes_ambiguous_word():
    tokens = ["<blank>", "▁THE", "▁CAT", "▁CUT", "<eos>"]
    lp = np.full((2, 5), -20.0); lp[0, 1] = -0.01
    lp[1, 3] = np.log(0.55); lp[1, 2] = np.log(0.45)       # acoustics prefer CUT
    lm = ctc_lm.WordLM(["the cat", "the cat"], [])
    assert ctc_lm.decode(lp, tokens, lm, alpha=0.0, beta=0.0) == "the cut"
    assert ctc_lm.decode(lp, tokens, lm, alpha=1.0, beta=0.0) == "the cat"


def test_kn_probabilities_are_normalised_and_smooth():
    import math
    lm = ctc_lm.WordLM(["the cat sat", "the dog sat", "a cat ran"], ["quokkaware"], extra=["the cat ran"], hot_boost=0.0)
    vocab = [w for w in lm.uni]
    for prev in ("<s>", "the", "cat", "never seen"):
        s = sum(math.exp(lm.logp(prev, w)) for w in vocab)
        assert 0.97 < s <= 1.0001, (prev, s)             # mass left over goes to unseen words
    assert lm.logp("the", "cat") > lm.logp("the", "ran") > lm.oov    # seen bigram > backoff-only > OOV
    assert lm.logp("<s>", "zebra") == lm.oov


def test_hotword_boost_and_extra_corpus():
    lm = ctc_lm.WordLM(["hello there"], ["quokkaware"], extra=["good morning"], hot_boost=2.0)
    plain = ctc_lm.WordLM(["hello there"], ["quokkaware"], extra=["good morning"], hot_boost=0.0)
    assert abs(lm.logp("hello", "quokkaware") - plain.logp("hello", "quokkaware") - 2.0) < 1e-9
    assert "morning" in lm.uni and lm.logp("good", "morning") > lm.oov


def test_load_corpus_and_empty_decode(tmp_path):
    f = tmp_path / "c.txt"; f.write_text("Hello, World!\n\n  it's fine \n", encoding="utf-8")
    assert ctc_lm.load_corpus(str(f)) == ["hello world", "it's fine"]
    assert ctc_lm.load_corpus(str(tmp_path / "missing.txt")) == []
    lp = np.full((3, 3), -20.0); lp[:, 0] = -0.001                  # all blanks
    assert ctc_lm.decode(lp, ["<blank>", "▁A", "<eos>"], ctc_lm.WordLM(["a"], [])) == ""


def test_shipped_phrases_are_clean():
    import re
    p = pathlib.Path(__file__).resolve().parents[1] / "everyday_phrases.txt"
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 1000 and len(set(lines)) == len(lines)
    assert all(re.fullmatch(r"[a-z' ]+", ln) and ln == ln.strip() for ln in lines)
