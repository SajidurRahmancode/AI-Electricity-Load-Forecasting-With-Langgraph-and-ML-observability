"""Configuration tests for JMA scraper service scope and prefecture filters."""

from backend.services.jma_scraper_service import JMAScraperService


class TestJmaScraperServiceConfig:
    def test_default_scope_keeps_multiple_prefectures(self, monkeypatch):
        monkeypatch.delenv("JMA_SCRAPER_SCOPE", raising=False)
        monkeypatch.delenv("JMA_SCRAPER_PREFECTURES", raising=False)

        svc = JMAScraperService()
        assert "Tokyo" in svc.prefectures
        assert "Osaka" in svc.prefectures

    def test_tokyo_scope_forces_tokyo_even_if_filter_excludes_it(self, monkeypatch):
        monkeypatch.setenv("JMA_SCRAPER_SCOPE", "tokyo_only")
        monkeypatch.setenv("JMA_SCRAPER_PREFECTURES", "Osaka")

        svc = JMAScraperService()
        assert list(svc.prefectures.keys()) == ["Tokyo"]
