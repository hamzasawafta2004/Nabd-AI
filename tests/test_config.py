from app.core.config import Settings


def test_settings_defaults(monkeypatch) -> None:
    for name in ("APP_NAME", "APP_ENV", "DEBUG", "LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings()

    assert settings.app_name == "Nabd AI"
    assert settings.app_env == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"


def test_settings_environment_overrides(monkeypatch) -> None:
    monkeypatch.setenv("APP_NAME", "Nabd Test")
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings()

    assert settings.app_name == "Nabd Test"
    assert settings.app_env == "testing"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"
