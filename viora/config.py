"""Application settings loaded from environment variables."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    elevenlabs_api_key: str = Field(default="", alias="ELEVENLABS_API_KEY")
    gemini_model: str = Field(default="gemini-2.0-flash")
    groq_vision_model: str = Field(
        default="meta-llama/llama-4-maverick-17b-128e-instruct"
    )
    groq_stt_model: str = Field(default="whisper-large-v3")
    elevenlabs_voice_id: str = Field(default="ZF6FPAbjXT4488VcRRnw")
    log_level: str = Field(default="INFO")


def get_settings() -> Settings:
    return Settings()
