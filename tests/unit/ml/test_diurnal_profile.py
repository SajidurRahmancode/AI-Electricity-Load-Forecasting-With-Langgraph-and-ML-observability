import pytest

from ml.feature_engineering import diurnal_profile as dp


@pytest.fixture(autouse=True)
def _clear_profile_cache():
    dp.reset_cache()
    yield
    dp.reset_cache()


def test_default_profile_path_exists():
    """Guards against the path regression that silently disabled hourly shaping."""
    assert dp._DEFAULT_PROFILE_PATH.exists(), (
        f"diurnal profile not found at {dp._DEFAULT_PROFILE_PATH}"
    )


def test_load_profile_returns_populated_profile():
    profile = dp.load_profile()
    assert profile, "profile loaded empty - hourly shaping would be disabled"
    assert "base_profile" in profile


def test_multipliers_are_not_flat():
    """A flat curve means every hour predicts the same load."""
    multipliers = [dp.multiplier(hour) for hour in range(24)]

    assert not all(m == 1.0 for m in multipliers), "diurnal curve is flat"
    assert max(multipliers) - min(multipliers) > 0.1, (
        "diurnal curve has implausibly little variation"
    )


def test_multipliers_follow_daily_demand_shape():
    """Overnight demand should sit below midday demand."""
    overnight = dp.multiplier(3)
    midday = dp.multiplier(12)

    assert overnight < midday


def test_multiplier_defaults_to_one_for_unknown_season():
    assert dp.multiplier(12, season="NotASeason") == pytest.approx(
        dp.multiplier(12), rel=1e-6
    )
