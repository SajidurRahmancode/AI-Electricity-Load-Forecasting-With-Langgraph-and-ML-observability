import subprocess
import sys

def main():
    print("Starting Local Dev Orchestrator...")
    
    # Start MLflow server (Disabled due to Python 3.14 compatibility bug in MLflow)
    # mlflow_proc = subprocess.Popen([
    #     sys.executable, "-m", "mlflow", "server", 
    #     "--backend-store-uri", "sqlite:///mlflow.db", 
    #     "--default-artifact-root", "./mlruns", 
    #     "--host", "127.0.0.1", 
    #     "--port", "5001"
    # ])

    # Start the worker
    worker_proc = subprocess.Popen([sys.executable, "run_worker.py"])
    
    # Start the API
    api_proc = subprocess.Popen([sys.executable, "run_api.py"])
    
    try:
        worker_proc.wait()
        api_proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down orchestrator...")
        worker_proc.terminate()
        api_proc.terminate()
        worker_proc.wait()
        api_proc.wait()
        print("Shutdown complete.")

if __name__ == '__main__':
    main()