"""The artifact cache must be keyed on the artifact path.

A single shared cache slot meant a loader constructed for a regional model
served whichever artifact happened to load first, while get_model_info() still
reported its own pkl_path.
"""

import time

import pytest

from ml.models.artifact_loader import ModelArtifactLoader


@pytest.fixture(autouse=True)
def _clear_cache():
    ModelArtifactLoader.reset_cache()
    yield
    ModelArtifactLoader.reset_cache()


def test_artifacts_are_isolated_per_path():
    default_loader = ModelArtifactLoader(pkl_path="shared/data/model_default.pkl")
    regional_loader = ModelArtifactLoader(pkl_path="shared/data/model_osaka.pkl")

    default_loader._store_artifact({"model_type": "default"})
    regional_loader._store_artifact({"model_type": "osaka"})

    assert default_loader._cached_artifact["model_type"] == "default"
    assert regional_loader._cached_artifact["model_type"] == "osaka"


def test_second_loader_does_not_inherit_first_artifact():
    first = ModelArtifactLoader(pkl_path="shared/data/model_a.pkl")
    first._store_artifact({"model_type": "a"})

    second = ModelArtifactLoader(pkl_path="shared/data/model_b.pkl")

    assert second._cached_artifact is None


def test_load_errors_are_isolated_per_path():
    a = ModelArtifactLoader(pkl_path="shared/data/model_a.pkl")
    b = ModelArtifactLoader(pkl_path="shared/data/model_b.pkl")

    a._fail("a is broken")

    assert a._load_error == "a is broken"
    assert b._load_error is None


def test_ttl_is_disabled_by_default():
    """Expiry forces an MLflow round trip under the lock, so it is opt-in."""
    assert ModelArtifactLoader.ARTIFACT_TTL_SECONDS <= 0

    loader = ModelArtifactLoader(pkl_path="shared/data/model_no_ttl.pkl")
    loader._store_artifact({"model_type": "fresh"})
    time.sleep(0.01)

    assert loader._cached_artifact is not None, "cache must not expire when TTL is off"


def test_artifact_expires_when_ttl_is_enabled(monkeypatch):
    loader = ModelArtifactLoader(pkl_path="shared/data/model_ttl.pkl")
    loader._store_artifact({"model_type": "stale"})

    assert loader._cached_artifact is not None

    monkeypatch.setattr(
        ModelArtifactLoader, "ARTIFACT_TTL_SECONDS", 0.001, raising=False
    )
    time.sleep(0.01)

    assert loader._cached_artifact is None, "retrained artifact would never be picked up"


def test_reset_cache_clears_everything():
    loader = ModelArtifactLoader(pkl_path="shared/data/model_reset.pkl")
    loader._store_artifact({"model_type": "x"})
    loader._fail("boom")

    ModelArtifactLoader.reset_cache()

    assert loader._cached_artifact is None
    assert loader._load_error is None
