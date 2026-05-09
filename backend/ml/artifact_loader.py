"""Model artifact loading and caching."""

import logging
import threading
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


class ModelArtifactLoader:
    """Thread-safe lazy loader and cache for trained pkl model artifacts.

    The pkl file is expected to be a dict with keys: ``pipeline``,
    ``feature_names``, ``model_type``, ``test_metrics``, ``trained_at``,
    ``version``, and optionally ``feature_importances``.

    Loading uses double-checked locking so the artifact is deserialized
    exactly once even under concurrent requests.
    """

    DEFAULT_PKL_PATH = "data/electricity_model_gb.pkl"

    def __init__(self, pkl_path: Optional[str] = None):
        """Initialize the loader.

        Args:
            pkl_path: Path to the joblib-serialized model dict.
                Falls back to ``DEFAULT_PKL_PATH`` when ``None``.
        """
        self.pkl_path = pkl_path or self.DEFAULT_PKL_PATH
        self._artifact: Optional[dict] = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    def load(self) -> bool:
        """Deserialize the pkl artifact on first call; subsequent calls return cached state.

        Returns:
            ``True`` if the artifact is loaded and ready, ``False`` on failure.
        """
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
        """Return the loaded model dict, or ``None`` if not yet loaded / load failed."""
        return self._artifact

    def is_available(self) -> bool:
        """Trigger a load attempt and return ``True`` when the artifact is usable."""
        return self.load()

    def get_model_info(self) -> dict:
        """Return a metadata dict for status/monitoring endpoints.

        Triggers a load if not already loaded.  On failure the dict
        contains ``available: False`` and the error message.
        """
        if not self.load():
            return {
                "available": False,
                "error": self._load_error,
                "pkl_path": self.pkl_path,
            }
        art = self._artifact
        m = art.get("test_metrics", {})
        return {
            "available": True,
            "pkl_path": self.pkl_path,
            "model_type": art.get("model_type", "unknown"),
            "version": art.get("version", "1.0"),
            "trained_at": str(art.get("trained_at", "unknown"))[:19],
            "target": art.get("target", "unknown"),
            "num_features": len(art.get("feature_names", [])),
            "feature_names": art.get("feature_names", []),
            "test_metrics": m,
            "train_metrics": art.get("train_metrics", {}),
            "top_features": dict(
                sorted(
                    art.get("feature_importances", {}).items(),
                    key=lambda x: -x[1],
                )[:10]
            ),
        }
