import os
from backend.core.config import MLFLOW_TRACKING_URI
import mlflow.sklearn
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

client = MlflowClient()
try:
    prod_model = client.get_model_version_by_alias("ElectricityModel_Tokyo", "Production")
    print("Found production model:", prod_model.version)
    pipe = mlflow.sklearn.load_model(f"models:/ElectricityModel_Tokyo@Production")
    regressor = pipe.named_steps.get("regressor")
    preprocessor = pipe.named_steps.get("preprocessor")
    print("Pre:", preprocessor)
    print("Reg:", regressor)
    num_cols = preprocessor.transformers_[0][2]
    transformed_names = num_cols + ["Season"]
    importances = {
        name: round(float(imp), 6)
        for name, imp in zip(transformed_names, regressor.feature_importances_)
    }
    print("Extracted Importances:", importances)
except Exception as e:
    print("Error:", e)
