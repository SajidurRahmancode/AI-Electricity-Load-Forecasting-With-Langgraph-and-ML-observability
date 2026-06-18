"""Tests for TEPCO actual-load fetch and ingestion pipeline."""

from datetime import date, datetime
from unittest.mock import MagicMock, patch

import pytest

from backend.infrastructure.tepco_actual_load import (
    _generate_synthetic_hourly,
    _parse_tepco_csv,
    fetch_tepco_actual_demand,
)


# ---------------------------------------------------------------------------
# Synthetic generation
# ---------------------------------------------------------------------------

class TestSyntheticGeneration:
    def test_returns_24_hours(self):
        rows = _generate_synthetic_hourly(date(2026, 4, 14))
        assert len(rows) == 24

    def test_hours_are_sequential(self):
        rows = _generate_synthetic_hourly(date(2026, 4, 14))
        hours = [r["hour"] for r in rows]
        assert hours == list(range(24))

    def test_all_records_have_required_keys(self):
        rows = _generate_synthetic_hourly(date(2026, 4, 14))
        for row in rows:
            assert "hour" in row
            assert "actual_load_mw" in row
            assert "source" in row
            assert "date" in row
            assert row["source"] == "synthetic_fallback"

    def test_values_are_positive(self):
        rows = _generate_synthetic_hourly(date(2026, 4, 14))
        for row in rows:
            assert row["actual_load_mw"] > 0

    def test_deterministic_per_date(self):
        """Same date should produce identical values."""
        a = _generate_synthetic_hourly(date(2026, 4, 14))
        b = _generate_synthetic_hourly(date(2026, 4, 14))
        assert a == b

    def test_different_dates_produce_different_values(self):
        a = _generate_synthetic_hourly(date(2026, 4, 14))
        b = _generate_synthetic_hourly(date(2026, 4, 15))
        vals_a = [r["actual_load_mw"] for r in a]
        vals_b = [r["actual_load_mw"] for r in b]
        assert vals_a != vals_b

    def test_diurnal_shape_peak_afternoon(self):
        """Peak demand should be in the afternoon hours (12-17)."""
        rows = _generate_synthetic_hourly(date(2026, 7, 1))
        vals = {r["hour"]: r["actual_load_mw"] for r in rows}
        afternoon_avg = sum(vals[h] for h in range(12, 18)) / 6
        night_avg = sum(vals[h] for h in range(0, 6)) / 6
        assert afternoon_avg > night_avg


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

class TestParseTepcoCSV:
    def test_parses_matching_date(self):
        csv_text = "2026/4/14,0:00,280\n2026/4/14,1:00,260\n"
        rows = _parse_tepco_csv(csv_text, date(2026, 4, 14))
        assert len(rows) == 2
        assert rows[0]["hour"] == 0
        assert rows[0]["actual_load_mw"] == 2800.0  # 280 万kW * 10
        assert rows[0]["source"] == "tepco"

    def test_ignores_non_matching_date(self):
        csv_text = "2026/4/13,0:00,280\n2026/4/14,1:00,260\n"
        rows = _parse_tepco_csv(csv_text, date(2026, 4, 14))
        assert len(rows) == 1
        assert rows[0]["hour"] == 1

    def test_handles_empty_csv(self):
        rows = _parse_tepco_csv("", date(2026, 4, 14))
        assert rows == []

    def test_handles_malformed_lines(self):
        csv_text = "bad line\n2026/4/14,0:00,280\nshort\n"
        rows = _parse_tepco_csv(csv_text, date(2026, 4, 14))
        assert len(rows) == 1


# ---------------------------------------------------------------------------
# fetch_tepco_actual_demand (integration / fallback)
# ---------------------------------------------------------------------------

class TestFetchTepcoActualDemand:
    def test_fallback_to_synthetic_when_network_fails(self):
        """When TEPCO URL is unreachable, should return synthetic data."""
        with patch("urllib.request.urlopen", side_effect=Exception("timeout")):
            result = fetch_tepco_actual_demand(date(2026, 4, 14))

        assert result["success"] is True
        assert result["source"] == "synthetic_fallback"
        assert result["record_count"] == 24

    def test_defaults_to_yesterday(self):
        """When no date is given, should fetch yesterday."""
        from datetime import timedelta
        with patch("urllib.request.urlopen", side_effect=Exception("timeout")):
            result = fetch_tepco_actual_demand()

        expected_date = (date.today() - timedelta(days=1)).isoformat()
        assert result["date"] == expected_date

    def test_result_contract(self):
        """Result should always have success, date, source, records, record_count."""
        with patch("urllib.request.urlopen", side_effect=Exception("net")):
            result = fetch_tepco_actual_demand(date(2026, 4, 14))

        assert "success" in result
        assert "date" in result
        assert "source" in result
        assert "records" in result
        assert "record_count" in result

    def test_successful_tepco_fetch(self):
        """When TEPCO returns valid CSV, should parse it."""
        csv_bytes = "2026/4/14,0:00,280\n2026/4/14,1:00,260\n".encode("shift_jis")
        mock_response = MagicMock()
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.return_value = csv_bytes

        with patch("urllib.request.urlopen", return_value=mock_response):
            result = fetch_tepco_actual_demand(date(2026, 4, 14))

        assert result["success"] is True
        assert result["source"] == "tepco"
        assert result["record_count"] == 2
