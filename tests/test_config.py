"""Configuration and import smoke tests."""

from viora.config import Settings


def test_settings_defaults() -> None:
    s = Settings()
    assert s.gemini_model == "gemini-2.0-flash"
    assert s.groq_stt_model == "whisper-large-v3"
