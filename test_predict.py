import sys
import logging
from backend.services.electricity_model_service import ElectricityModelService

logging.basicConfig(level=logging.DEBUG)

def test():
    svc = ElectricityModelService()
    try:
        res = svc.predict_for_weather_orchestrated(location="tokyo")
        print("SUCCESS:", res)
    except Exception as e:
        print("EXCEPTION:", type(e), str(e))
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test()
