"""The quality, backtest and promotion gates must actually be wired in.

All three were written but left disconnected: both trainers hardcoded
quality_gates/backtest_report/promotion_gate to None, which also silently
disabled _check_artifact_pin (it returns early unless the existing artifact
records a passed gate).

These assertions read the source rather than importing the module, because
lightgbm is an optional-at-test-time dependency.
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LGBM_SOURCE = (REPO_ROOT / "ml" / "training" / "train_electricity_model_lgbm.py").read_text(
    encoding="utf-8"
)


def test_quality_gates_are_invoked():
    assert "assert_training_quality(raw)" in LGBM_SOURCE


def test_backtest_and_promotion_gate_are_invoked():
    assert "run_walkforward_backtests(" in LGBM_SOURCE
    assert "evaluate_promotion_gate(" in LGBM_SOURCE


def test_artifact_no_longer_hardcodes_none_gates():
    for dead in (
        '"quality_gates": None',
        '"backtest_report": None',
        '"promotion_gate": None',
    ):
        assert dead not in LGBM_SOURCE, f"gate still hardcoded: {dead}"


def test_a_failed_backtest_does_not_look_like_a_passed_gate():
    assert '"passed": False' in LGBM_SOURCE
    assert "backtest_error" in LGBM_SOURCE


def test_backtest_is_opt_out_not_opt_in():
    assert "run_backtest: bool = True" in LGBM_SOURCE


def test_lightgbm_is_a_declared_dependency():
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "lightgbm" in requirements


class TestArtifactPin:
    """The pin only engages once an artifact records a passed gate."""

    @pytest.fixture
    def check_pin(self):
        pytest.importorskip("lightgbm", reason="lightgbm not installed in this env")
        from ml.training.train_electricity_model_lgbm import _check_artifact_pin

        return _check_artifact_pin

    def _write(self, path, mae, gate_passed):
        import joblib

        joblib.dump(
            {"test_metrics": {"MAE": mae}, "promotion_gate": {"passed": gate_passed}},
            path,
        )

    def test_refuses_a_worse_candidate(self, check_pin, tmp_path):
        artifact = tmp_path / "model.pkl"
        self._write(artifact, mae=100.0, gate_passed=True)

        with pytest.raises(RuntimeError, match="Artifact pin"):
            check_pin(str(artifact), {"MAE": 150.0}, "MAE")

    def test_allows_a_better_candidate(self, check_pin, tmp_path):
        artifact = tmp_path / "model.pkl"
        self._write(artifact, mae=100.0, gate_passed=True)

        check_pin(str(artifact), {"MAE": 80.0}, "MAE")  # must not raise

    def test_does_not_engage_without_a_passed_gate(self, check_pin, tmp_path):
        """Reproduces the old behaviour: no gate recorded means no protection."""
        artifact = tmp_path / "model.pkl"
        self._write(artifact, mae=100.0, gate_passed=False)

        check_pin(str(artifact), {"MAE": 150.0}, "MAE")  # must not raise
