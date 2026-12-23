# We handle the thread-safe loading and caching of our serialized machine learning models here.

import logging
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


@dataclass
class ModelMetadataInfo:
    # A structured container for machine learning model metadata, ensuring consistent information about model availability, evaluation metrics, and feature importances.
    available: bool
    pkl_path: str
    error: Optional[str] = None
    model_type: str = "unknown"
    version: str = "1.0"
    trained_at: str = "unknown"
    target: str = "unknown"
    num_features: int = 0
    feature_names: List[str] = field(default_factory=list)
    test_metrics: Dict[str, Any] = field(default_factory=dict)
    train_metrics: Dict[str, Any] = field(default_factory=dict)
    top_features: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


class ModelArtifactLoader:
    # A thread-safe caching loader that ensures our trained model artifact is deserialized
    # exactly once into memory, preventing duplicate file reads during concurrent API requests.

    DEFAULT_PKL_PATH = "shared/data/electricity_model_gb.pkl"
    FAILURE_CACHE_TTL_SECONDS = 60.0
    # How long a loaded artifact is reused. Disabled by default: expiry forces
    # load() to re-run the MLflow registry lookup (no timeout) while holding
    # _global_lock, stalling every concurrent predict(). Retraining calls
    # reset_cache() explicitly, so a TTL is only needed when artifacts are
    # replaced out-of-band. Set ARTIFACT_TTL_SECONDS>0 to enable.
    ARTIFACT_TTL_SECONDS = float(os.getenv("ARTIFACT_TTL_SECONDS", "0"))

    # Caches are keyed by artifact path: a single shared slot meant a loader
    # for a regional model silently served whichever artifact was loaded first,
    # while still reporting its own pkl_path from get_model_info().
    _global_artifacts: Dict[str, dict] = {}
    # Reentrant: load() holds this while reading _cached_artifact, which may in
    # turn take it to evict an expired entry.
    _global_lock = threading.RLock()
    _global_load_errors: Dict[str, Optional[str]] = {}
    _global_last_failure_at: Dict[str, float] = {}
    _global_loaded_at: Dict[str, float] = {}

    def __init__(self, pkl_path: Optional[str] = None):
        # Sets up the loader with the target pickle path, falling back to our default model if none is provided.
        self.pkl_path = pkl_path or self.DEFAULT_PKL_PATH

    @classmethod
    def reset_cache(cls) -> None:
        """Drop every cached artifact. Primarily for tests and after retraining."""
        with cls._global_lock:
            cls._global_artifacts.clear()
            cls._global_load_errors.clear()
            cls._global_last_failure_at.clear()
            cls._global_loaded_at.clear()

    @property
    def _cached_artifact(self) -> Optional[dict]:
        """The artifact cached for this loader's path, if still fresh."""
        artifact = ModelArtifactLoader._global_artifacts.get(self.pkl_path)
        if artifact is None:
            return None

        ttl = self.ARTIFACT_TTL_SECONDS
        if ttl <= 0:
            return artifact

        loaded_at = ModelArtifactLoader._global_loaded_at.get(self.pkl_path)
        if loaded_at is not None and (time.monotonic() - loaded_at) > ttl:
            # Evict under the lock; concurrent predictions read these dicts.
            with ModelArtifactLoader._global_lock:
                cached_at = ModelArtifactLoader._global_loaded_at.get(self.pkl_path)
                if cached_at is not None and (time.monotonic() - cached_at) > ttl:
                    ModelArtifactLoader._global_artifacts.pop(self.pkl_path, None)
                    ModelArtifactLoader._global_loaded_at.pop(self.pkl_path, None)
            return None

        return artifact

    def _store_artifact(self, artifact: dict) -> None:
        ModelArtifactLoader._global_artifacts[self.pkl_path] = artifact
        ModelArtifactLoader._global_loaded_at[self.pkl_path] = time.monotonic()
        ModelArtifactLoader._global_load_errors.pop(self.pkl_path, None)
        ModelArtifactLoader._global_last_failure_at.pop(self.pkl_path, None)

    @property
    def _load_error(self) -> Optional[str]:
        # Per-path, so callers see the failure reason for their own artifact.
        return ModelArtifactLoader._global_load_errors.get(self.pkl_path)

    @_load_error.setter
    def _load_error(self, value: Optional[str]) -> None:
        ModelArtifactLoader._global_load_errors[self.pkl_path] = value

    def _fail(self, message: str) -> bool:
        # Records the failure and starts a short cooldown before the next retry is attempted.
        self._load_error = message
        ModelArtifactLoader._global_last_failure_at[self.pkl_path] = time.monotonic()
        return False

    def load(self) -> bool:
        # Deserializes the model artifact from MLflow on the first call
        if self._cached_artifact is not None:
            return True

        last_failure = ModelArtifactLoader._global_last_failure_at.get(self.pkl_path)
        if last_failure is not None and (time.monotonic() - last_failure) < self.FAILURE_CACHE_TTL_SECONDS:
            return False

        with ModelArtifactLoader._global_lock:
            if self._cached_artifact is not None:
                return True
            try:
                import mlflow
                import mlflow.sklearn
                from mlflow.tracking import MlflowClient
                from app.backend.core.config import MLFLOW_TRACKING_URI

                mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
                
                # Extract region from pkl_path (e.g. data/electricity_model_lgbm_osaka.pkl -> osaka)
                filename = Path(self.pkl_path).stem
                region_slug = "Tokyo"
                for base in ["electricity_model_lgbm", "electricity_load_model"]:
                    if filename.startswith(base + "_"):
                        possible_slug = filename[len(base)+1:]
                        if possible_slug not in ["short", "medium", "long", "quantiles"]:
                            region_slug = possible_slug.capitalize()
                        break
                
                region = region_slug
                model_name = f"ElectricityModel_{region}"
                client = MlflowClient()
                
                # Fetch Production alias from MLflow Registry
                try:
                    prod_model = client.get_model_version_by_alias(model_name, "Production")
                    run = client.get_run(prod_model.run_id)
                except Exception as e:
                    message = f"Model {model_name} with alias 'Production' not found in MLflow: {e}"
                    log.warning("⚡ %s", message)
                    return self._fail(message)

                # Load the pipeline
                model_uri = f"models:/{model_name}@Production"
                pipe = mlflow.sklearn.load_model(model_uri)
                
                # Reconstruct artifact dictionary from MLflow metadata
                test_metrics = {
                    "MAE": run.data.metrics.get("test_mae", "N/A"),
                    "RMSE": run.data.metrics.get("test_rmse", "N/A"),
                    "R2": run.data.metrics.get("test_r2", "N/A"),
                }
                
                feature_names = []
                if hasattr(pipe, "feature_names_in_"):
                    feature_names = pipe.feature_names_in_.tolist()

                feature_importances = {}
                try:
                    regressor = pipe.named_steps.get("regressor")
                    preprocessor = pipe.named_steps.get("preprocessor")
                    if regressor and hasattr(regressor, "feature_importances_") and preprocessor:
                        num_cols = preprocessor.transformers_[0][2]
                        cat_cols = preprocessor.transformers_[1][2] if len(preprocessor.transformers_) > 1 else []
                        transformed_names = list(num_cols) + list(cat_cols)
                        feature_importances = {
                            name: round(float(imp), 6)
                            for name, imp in zip(transformed_names, regressor.feature_importances_)
                        }
                except Exception as e:
                    log.warning("⚡ Could not extract feature importances from MLflow pipeline: %s", e)

                self._store_artifact({
                    "pipeline": pipe,
                    "model_type": run.data.params.get("model_type", "unknown"),
                    "trained_at": run.info.start_time,
                    "test_metrics": test_metrics,
                    "version": prod_model.version,
                    "target": "Real_Used_Volume",
                    "feature_names": feature_names,
                    "train_metrics": {},
                    "feature_importances": feature_importances,
                })

                m = (self._cached_artifact or {}).get("test_metrics", {})
                log.info(
                    "⚡ ElectricityModel loaded from MLflow  type=%s  R²=%s  MAE=%s MW  "
                    "version=%s",
                    (self._cached_artifact or {}).get("model_type", "unknown"),
                    m.get("R2", "N/A"),
                    m.get("MAE", "N/A"),
                    prod_model.version,
                )
                return True
            except Exception as exc:
                log.warning("⚡ Failed to load from MLflow (%s). Falling back to local pkl: %s", exc, self.pkl_path)
                try:
                    import joblib
                    path = Path(self.pkl_path)
                    if not path.exists():
                        message = f"Model file not found: {self.pkl_path}"
                        log.warning("⚡ %s", message)
                        return self._fail(message)

                    self._store_artifact(joblib.load(path))

                    m = (self._cached_artifact or {}).get("test_metrics", {})
                    log.info(
                        "⚡ ElectricityModel loaded locally type=%s  R²=%s  MAE=%s MW  "
                        "trained=%s",
                        (self._cached_artifact or {}).get("model_type", "unknown"),
                        m.get("R2", "N/A"),
                        m.get("MAE", "N/A"),
                        str((self._cached_artifact or {}).get("trained_at", "unknown"))[:19],
                    )
                    return True
                except Exception as local_exc:
                    log.error("⚡ Failed to load electricity model entirely: %s", local_exc)
                    return self._fail(str(local_exc))

    @property
    def artifact(self) -> Optional[dict]:
        # Provides access to the loaded model dictionary, returning None if the load hasn't happened or failed.
        # Goes through load() so that an entry evicted by the TTL is reloaded
        # rather than surfacing as None to callers that never call load().
        cached = self._cached_artifact
        if cached is not None:
            return cached
        return self._cached_artifact if self.load() else None

    def is_available(self) -> bool:
        # Verifies whether our model artifact is successfully loaded and ready for prediction.
        return self.load()

    def get_model_info(self) -> dict:
        # Pulls out comprehensive model metadata—including evaluation metrics and top feature importances—for our health dashboard.
        if not self.load():
            return ModelMetadataInfo(
                available=False,
                pkl_path=self.pkl_path,
                error=self._load_error,
            ).to_dict()
        art = self._cached_artifact or {}
        m = art.get("test_metrics", {})
        top = dict(
            sorted(
                art.get("feature_importances", {}).items(),
                key=lambda x: -x[1],
            )[:10]
        )
        # We return a structured dictionary of model metadata, including availability, performance metrics, and feature importance rankings, 
        # to support our health monitoring dashboard.
        res = ModelMetadataInfo(
            available=True,
            pkl_path=self.pkl_path,
            model_type=art.get("model_type", "unknown"),
            version=art.get("version", "1.0"),
            trained_at=str(art.get("trained_at", "unknown"))[:19],
            target=art.get("target", "unknown"),
            num_features=len(art.get("feature_names", [])),
            feature_names=art.get("feature_names", []),
            test_metrics=m,
            train_metrics=art.get("train_metrics", {}),
            top_features=top,
        )
        return res.to_dict()
