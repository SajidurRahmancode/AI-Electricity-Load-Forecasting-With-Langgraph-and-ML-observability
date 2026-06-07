# We handle the thread-safe loading and caching of our serialized machine learning models here.

import logging
import threading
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

    DEFAULT_PKL_PATH = "data/electricity_model_gb.pkl"

    def __init__(self, pkl_path: Optional[str] = None):
        # Sets up the loader with the target pickle path, falling back to our default model if none is provided.
        self.pkl_path = pkl_path or self.DEFAULT_PKL_PATH
        self._artifact: Optional[dict] = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    def load(self) -> bool:
        # Deserializes the model artifact on the first call and returns the cached instance on all subsequent requests.
        if self._artifact is not None:
            return True

        with self._lock:
            if self._artifact is not None:
                return True
            try:
                import joblib
                path = Path(self.pkl_path)
                if not path.exists():
                    self._load_error = f"Model file not found: {self.pkl_path}"
                    log.warning("⚡ %s", self._load_error)
                    return False

                self._artifact = joblib.load(path)

                m = self._artifact.get("test_metrics", {})
                log.info(
                    "⚡ ElectricityModel loaded  type=%s  R²=%s  MAE=%s MW  "
                    "MAPE=%s%%  trained=%s",
                    self._artifact.get("model_type", "unknown"),
                    m.get("R2", "N/A"),
                    m.get("MAE", "N/A"),
                    m.get("MAPE_%", "N/A"),
                    str(self._artifact.get("trained_at", "unknown"))[:19],
                )
                return True
            except Exception as exc:
                self._load_error = str(exc)
                log.error("⚡ Failed to load electricity model: %s", exc)
                return False

    @property
    def artifact(self) -> Optional[dict]:
        # Provides access to the loaded model dictionary, returning None if the load hasn't happened or failed.
        return self._artifact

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
        art = self._artifact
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
