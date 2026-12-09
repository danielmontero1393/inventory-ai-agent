import pytest

from inventory_agent.config import (
    DEFAULT_API_URL,
    DEFAULT_MODEL,
    ConfigError,
    Settings,
    read_gemini_config,
)

VARIABLES = [
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "INVENTORY_API_URL",
    "INVENTORY_API_EMAIL",
    "INVENTORY_API_PASSWORD",
]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    # Start every test with none of the variables set, and away from any real .env file.
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def set_required(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "key-123")
    monkeypatch.setenv("INVENTORY_API_EMAIL", "agent@example.com")
    monkeypatch.setenv("INVENTORY_API_PASSWORD", "agent-password-123")


def test_names_every_missing_setting():
    with pytest.raises(ConfigError) as error:
        Settings.from_env()

    for name in ("GEMINI_API_KEY", "INVENTORY_API_EMAIL", "INVENTORY_API_PASSWORD"):
        assert name in str(error.value)


def test_uses_defaults_for_optional_settings(monkeypatch):
    set_required(monkeypatch)

    settings = Settings.from_env()

    assert settings.gemini_model == DEFAULT_MODEL
    assert settings.api_url == DEFAULT_API_URL


def test_reads_optional_settings_and_trims_the_trailing_slash(monkeypatch):
    set_required(monkeypatch)
    monkeypatch.setenv("GEMINI_MODEL", "another-model")
    monkeypatch.setenv("INVENTORY_API_URL", "https://api.example.com/")

    settings = Settings.from_env()

    assert settings.gemini_model == "another-model"
    assert settings.api_url == "https://api.example.com"


def test_reads_a_dotenv_file(tmp_path):
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=from-file\nINVENTORY_API_EMAIL=a@example.com\nINVENTORY_API_PASSWORD=pw-from-file-123\n"
    )

    assert Settings.from_env().gemini_api_key == "from-file"


def test_never_prints_secrets(monkeypatch):
    set_required(monkeypatch)

    printed = repr(Settings.from_env())

    assert "key-123" not in printed
    assert "agent-password-123" not in printed
    assert "agent@example.com" in printed


def test_read_gemini_config_requires_only_gemini_key(monkeypatch):
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        read_gemini_config()

    monkeypatch.setenv("GEMINI_API_KEY", "key-only")
    assert read_gemini_config() == ("key-only", DEFAULT_MODEL)
