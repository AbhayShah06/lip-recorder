import json
import config
import model


def test_lm_flag_default_is_in_schema():
    assert "lm_rescoring" in config.USER_DEFAULTS and "lm_rescoring" in config.SCHEMA
    assert config.coerce("lm_rescoring", True) is True


def test_lm_enabled_by_live_json_and_env(tmp_path):
    assert model.lm_enabled(None, env={}) is False
    assert model.lm_enabled(str(tmp_path), env={}) == bool(config.USER_DEFAULTS["lm_rescoring"])
    (tmp_path / "live.json").write_text(json.dumps({"lm_rescoring": True}))
    assert model.lm_enabled(str(tmp_path), env={}) is True
    assert model.lm_enabled(str(tmp_path), env={"LIP_LM": "0"}) is False
    (tmp_path / "live.json").write_text(json.dumps({"lm_rescoring": False}))
    assert model.lm_enabled(str(tmp_path), env={"LIP_LM": "1"}) is True


def test_build_profile_lm_uses_hotwords_and_phrases(tmp_path):
    (tmp_path / "hotwords.txt").write_text("quokkaware\nPied Piper\n")
    lm = model.build_profile_lm(str(tmp_path))
    assert "quokkaware" in lm.uni and "hello" in lm.uni
