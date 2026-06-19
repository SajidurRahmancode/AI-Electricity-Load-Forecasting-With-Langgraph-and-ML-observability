import logging
from backend.ml.artifact_loader import ModelArtifactLoader
from backend.services.electricity_model_service import ElectricityModelService

logging.basicConfig(level=logging.INFO)

loader = ModelArtifactLoader(pkl_path="data/electricity_model_gb.pkl")
success = loader.load()
print("Loader success:", success)
print("Model info:", loader.get_model_info())
