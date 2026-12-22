"""The drift scheduler's retrain entry point must exist and be callable.

schedulers.py imported run_retrain_from_policy, which did not exist, so every
drift trigger raised ImportError into a broad except and no retrain ever ran.
"""

import inspect
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_run_retrain_from_policy_exists():
    from ml.training.train_electricity_model import run_retrain_from_policy

    assert callable(run_retrain_from_policy)


def test_signature_matches_scheduler_call():
    """Guards the exact keywords schedulers.py passes."""
    from ml.training.train_electricity_model import run_retrain_from_policy

    params = inspect.signature(run_retrain_from_policy).parameters
    for keyword in (
        "region",
        "real_data_path",
        "csv_path",
        "model_type",
        "forward_features_only",
    ):
        assert keyword in params, f"scheduler passes {keyword!r}"


def test_scheduler_import_resolves():
    """Import the symbol the way schedulers.py does."""
    module = __import__(
        "ml.training.train_electricity_model", fromlist=["run_retrain_from_policy"]
    )
    assert hasattr(module, "run_retrain_from_policy")


def test_retrain_delegates_to_train(monkeypatch):
    import ml.training.train_electricity_model as tem

    captured = {}

    def fake_train(**kwargs):
        captured.update(kwargs)
        return {"model_type": "GradientBoosting", "trained_at": "now", "test_metrics": {}}

    monkeypatch.setattr(tem, "train", fake_train)

    result = tem.run_retrain_from_policy(
        region="Tokyo",
        csv_path="some.csv",
        model_type="GradientBoosting",
        forward_features_only=True,
    )

    assert result["model_type"] == "GradientBoosting"
    assert captured["csv_path"] == "some.csv"
    # A regional retrain must not overwrite the shared default artifact.
    assert "tokyo" in captured["out_path"].lower()


def test_default_training_csv_exists():
    """DEFAULT_CSV previously pointed at <root>/data instead of shared/data."""
    from ml.training.train_electricity_model import DEFAULT_CSV

    assert Path(DEFAULT_CSV).exists(), f"training CSV missing at {DEFAULT_CSV}"


def test_scheduler_default_csv_exists():
    """The scheduler's fallback dataset must be a file that ships with the repo."""
    source = (
        REPO_ROOT / "app" / "backend" / "infrastructure" / "schedulers.py"
    ).read_text(encoding="utf-8")

    import re

    match = re.search(r'RETRAIN_CSV_PATH",\s*"([^"]+)"', source)
    assert match, "RETRAIN_CSV_PATH default not found"
    assert (REPO_ROOT / match.group(1)).exists(), (
        f"scheduler default CSV missing: {match.group(1)}"
    )


def test_write_path_does_not_clobber_shared_default():
    """A regional retrain must target its own artifact, not the shared default."""
    from ml.models.model_registry import (
        regional_artifact_path,
        resolve_regional_model_path,
    )

    base = "shared/data/electricity_model_gb.pkl"

    write_path = regional_artifact_path(base, "Tokyo")
    assert write_path != base
    assert "tokyo" in write_path.lower()

    # The read-side resolver intentionally falls back to the default when no
    # regional artifact exists; that is why writes must not go through it.
    assert resolve_regional_model_path(base, "Tokyo") == base


def test_write_path_for_unnamed_region_is_the_default():
    from ml.models.model_registry import regional_artifact_path

    base = "shared/data/electricity_model_gb.pkl"
    assert regional_artifact_path(base, None) == base
    assert regional_artifact_path(base, "") == base
