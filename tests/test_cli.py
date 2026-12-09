import pytest

from inventory_agent import cli


@pytest.mark.parametrize("typed", ["y", "Y", "yes", "s", "si", "sí", "  Yes  "])
def test_approves_only_on_an_explicit_yes(monkeypatch, typed):
    monkeypatch.setattr("builtins.input", lambda prompt: typed)

    assert cli._confirm("Create an order") is True


@pytest.mark.parametrize("typed", ["", "n", "no", "maybe", "ok", "yess"])
def test_anything_else_is_a_no(monkeypatch, typed):
    monkeypatch.setattr("builtins.input", lambda prompt: typed)

    assert cli._confirm("Create an order") is False


def test_closing_the_input_is_a_no(monkeypatch):
    def closed(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)

    assert cli._confirm("Create an order") is False


def test_shows_what_will_happen_before_asking(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    cli._confirm("Create an order for Acme Retail")

    assert "Create an order for Acme Retail" in capsys.readouterr().out


def test_stops_with_a_clear_message_when_settings_are_missing(monkeypatch, tmp_path):
    for name in ("GEMINI_API_KEY", "INVENTORY_API_EMAIL", "INVENTORY_API_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["inventory-agent"])

    with pytest.raises(SystemExit) as stop:
        cli.main()

    assert "Configuration error" in str(stop.value)
    assert "GEMINI_API_KEY" in str(stop.value)
