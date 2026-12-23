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


def test_scheduler_defers_to_the_repo_anchored_default_csv():
    """The scheduler must not hardcode a CWD-relative dataset path.

    A relative default was always passed through, so run_retrain_from_policy
    never reached its repo-root-anchored DEFAULT_CSV and every retrain failed
    unless the worker happened to start in the repo root.
    """
    source = (
        REPO_ROOT / "app" / "backend" / "infrastructure" / "schedulers.py"
    ).read_text(encoding="utf-8")

    import re

    assert not re.search(r'RETRAIN_CSV_PATH"\s*,\s*"[^"]+"', source), (
        "scheduler still hardcodes a relative RETRAIN_CSV_PATH default"
    )
    assert 'os.getenv("RETRAIN_CSV_PATH") or None' in source


def _patch_lgbm(monkeypatch, captured):
    """Stub the LightGBM trainer module.

    run_retrain_from_policy imports it lazily, and lightgbm itself is not
    necessarily installed in the test environment; the dispatch logic is what
    these tests exercise, not the trainer.
    """
    import sys
    import types

    def fake_train(**kwargs):
        captured.update(kwargs)
        return {"model_type": "LightGBM", "trained_at": "now", "test_metrics": {}}

    stub = types.ModuleType("ml.training.train_electricity_model_lgbm")
    stub.train = fake_train
    monkeypatch.setitem(
        sys.modules, "ml.training.train_electricity_model_lgbm", stub
    )


def test_retrain_falls_back_to_default_csv_when_unset(monkeypatch):
    import ml.training.train_electricity_model as tem

    captured = {}
    _patch_lgbm(monkeypatch, captured)

    tem.run_retrain_from_policy(region="Tokyo", csv_path=None)

    assert Path(captured["csv_path"]).exists(), (
        f"fallback CSV does not exist: {captured['csv_path']}"
    )


def test_retrain_defaults_to_the_algorithm_serving_loads(monkeypatch):
    """Serving reads the LightGBM artifact; GradientBoosting was superseded."""
    import ml.training.train_electricity_model as tem

    captured = {}
    _patch_lgbm(monkeypatch, captured)

    artifact = tem.run_retrain_from_policy(region="Tokyo")

    assert artifact["model_type"] == "LightGBM"
    assert captured, "LightGBM trainer was not invoked"


def test_retrain_writes_a_candidate_not_the_served_artifact(monkeypatch):
    import ml.training.train_electricity_model as tem
    from ml.models.model_registry import SERVING_MODEL_PATH

    captured = {}
    _patch_lgbm(monkeypatch, captured)

    artifact = tem.run_retrain_from_policy(region="Tokyo")

    assert captured["out_path"] != SERVING_MODEL_PATH
    assert "candidate" in captured["out_path"]
    assert artifact["promoted"] is False
    assert artifact["candidate_path"] == captured["out_path"]


def test_unsupported_model_type_is_rejected():
    import ml.training.train_electricity_model as tem

    with pytest.raises(ValueError, match="Unsupported RETRAIN_MODEL_TYPE"):
        tem.run_retrain_from_policy(region="Tokyo", model_type="RandomForest")


def test_serving_path_has_a_single_source_of_truth():
    """Training and serving must not hardcode different filenames."""
    from app.backend.services.electricity_model_service import ElectricityModelService
    from ml.models.model_registry import SERVING_MODEL_PATH

    assert ElectricityModelService.PKL_PATH == SERVING_MODEL_PATH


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
