"""Model artifact loading, caching, and path resolution."""

import logging
import threading
from pathlib import Path
from typing import Optional

from backend.ml.model_registry import (
    normalize_region_slug,
    resolve_horizon_model_path,
    resolve_quantile_pack_path,
    resolve_regional_model_path,
)

log = logging.getLogger(__name__)


class ModelArtifactLoader:
    """Thread-safe lazy loader and cache for trained pkl model artifacts."""

    DEFAULT_PKL_PATH = "data/electricity_model_rf.pkl"

    def __init__(self, pkl_path: Optional[str] = None):
        self.pkl_path = pkl_path or self.DEFAULT_PKL_PATH
        self._artifact: Optional[dict] = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None
        self._artifacts_by_path: dict[str, dict] = {}
        self._failed_artifact_mtime_by_path: dict[str, Optional[float]] = {}
        self._quantile_packs_by_path: dict[str, dict] = {}

    def load(self) -> bool:
        return self.load_artifact_for_path(self.pkl_path) is not None

    def load_artifact_for_path(self, model_path: str) -> Optional[dict]:
        cache_key = model_path.replace("\\", "/")

        path = Path(model_path)
        current_mtime = path.stat().st_mtime if path.exists() else None

        if cache_key in self._artifacts_by_path:
            return self._artifacts_by_path[cache_key]
        if self._failed_artifact_mtime_by_path.get(cache_key) == current_mtime:
            return None

        with self._lock:
            path = Path(model_path)
            current_mtime = path.stat().st_mtime if path.exists() else None
            if cache_key in self._artifacts_by_path:
                return self._artifacts_by_path[cache_key]
            if self._failed_artifact_mtime_by_path.get(cache_key) == current_mtime:
                return None
            try:
                import joblib
                if not path.exists():
                    self._load_error = f"Model file not found: {model_path}"
                    log.warning("⚡ %s", self._load_error)
                    self._failed_artifact_mtime_by_path[cache_key] = None
                    return None

                artifact = joblib.load(path)
                self._artifacts_by_path[cache_key] = artifact
                self._failed_artifact_mtime_by_path.pop(cache_key, None)
                if cache_key == self.pkl_path.replace("\\", "/"):
                    self._artifact = artifact

                m = artifact.get("test_metrics", {})
                log.info(
                    "⚡ ElectricityModel loaded  type=%s  R²=%s  MAE=%s MW  "
                    "MAPE=%s%%  trained=%s",
                    artifact.get("model_type", "unknown"),
                    m.get("R2", "N/A"),
                    m.get("MAE", "N/A"),
                    m.get("MAPE_%", "N/A"),
                    str(artifact.get("trained_at", "unknown"))[:19],
                )
                return artifact
            except Exception as exc:
                self._load_error = str(exc)
                log.error("⚡ Failed to load electricity model: %s", exc)
                self._failed_artifact_mtime_by_path[cache_key] = current_mtime
                return None

    def resolve_model_path(self, location: Optional[str], horizon_hours: Optional[int] = None) -> str:
        path = resolve_regional_model_path(self.pkl_path, location)
        if horizon_hours is not None:
            path = resolve_horizon_model_path(path, horizon_hours)
        log.log(5, "⚡ resolve_model_path location=%s horizon=%s -> %s", location, horizon_hours, path)
        return path

    def load_quantile_pack(self, model_path: str) -> Optional[dict]:
        pack_path = resolve_quantile_pack_path(model_path)
        cache_key = pack_path.replace("\\", "/")
        if cache_key in self._quantile_packs_by_path:
            log.log(5, "⚡ Quantile pack cache hit: %s", cache_key)
            return self._quantile_packs_by_path[cache_key]

        path = Path(pack_path)
        if not path.exists():
            log.debug("⚡ Quantile pack not found at %s", pack_path)
            return None

        try:
            import joblib

            pack = joblib.load(path)
            self._quantile_packs_by_path[cache_key] = pack
            log.info("⚡ Quantile pack loaded: %s", pack_path)
            return pack
        except Exception as exc:
            log.warning("⚡ Failed to load quantile pack %s: %s", pack_path, exc)
            return None

    def is_available(self) -> bool:
        return self.load()

    def get_model_info(self) -> dict:
        log.debug("⚡ get_model_info called pkl_path=%s", self.pkl_path)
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
