"""Settings, read from environment variables (or from a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import find_dotenv, load_dotenv

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_API_URL = "http://localhost:8080"


class ConfigError(Exception):
    """A required setting is missing."""


def read_gemini_config() -> tuple[str, str]:
    """Reads only the Gemini API key and model name (used by real-model evaluations)."""
    load_dotenv(find_dotenv(usecwd=True))
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "Missing setting: GEMINI_API_KEY. Copy .env.example to .env and fill it in."
        )
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    return api_key, model


@dataclass(frozen=True)
class Settings:
    # repr=False keeps secrets out of logs and error messages if the object is ever printed.
    gemini_api_key: str = field(repr=False)
    gemini_model: str
    api_url: str
    api_email: str
    api_password: str = field(repr=False)

    @classmethod
    def from_env(cls) -> Settings:
        # Reads ".env" from the folder the command is run in (or a parent folder), if there is one.
        # Real environment variables win over the file.
        load_dotenv(find_dotenv(usecwd=True))

        required = {
            "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", "").strip(),
            "INVENTORY_API_EMAIL": os.getenv("INVENTORY_API_EMAIL", "").strip(),
            "INVENTORY_API_PASSWORD": os.getenv("INVENTORY_API_PASSWORD", ""),
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ConfigError(
                "Missing settings: "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill it in."
            )

        return cls(
            gemini_api_key=required["GEMINI_API_KEY"],
            gemini_model=os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL,
            api_url=(os.getenv("INVENTORY_API_URL", "").strip() or DEFAULT_API_URL).rstrip("/"),
            api_email=required["INVENTORY_API_EMAIL"],
            api_password=required["INVENTORY_API_PASSWORD"],
        )
