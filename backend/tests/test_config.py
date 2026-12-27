from app.config import _first_env


def test_first_env_prefers_primary_name(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "primary")
    monkeypatch.setenv("GEMINI_API_KEY", "legacy")

    assert _first_env("LLM_API_KEY", "GEMINI_API_KEY") == "primary"


def test_first_env_uses_legacy_name_when_primary_is_blank(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", " ")
    monkeypatch.setenv("GEMINI_API_KEY", "legacy")

    assert _first_env("LLM_API_KEY", "GEMINI_API_KEY") == "legacy"


def test_first_env_uses_default_when_names_are_unset(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert _first_env("LLM_API_KEY", "GEMINI_API_KEY", default="default") == "default"
