import pytest

from pubmed_cove.config import Settings


def make(**kw):
    return Settings(_env_file=None, **kw)


def test_require_keys_missing_both(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY.*HF_TOKEN"):
        make().require_keys()


def test_require_keys_missing_one(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError) as e:
        make(openai_api_key="k").require_keys()
    assert "HF_TOKEN" in str(e.value) and "OPENAI_API_KEY" not in str(e.value)


def test_require_keys_ok():
    assert make(openai_api_key="k", hf_token="t").require_keys() == ("k", "t")
