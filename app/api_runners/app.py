import subprocess
import sys

def main():
    print("Starting Local Dev Orchestrator...")
    
    # Start the worker
    worker_proc = subprocess.Popen([sys.executable, "app/workers/run_worker.py"])
    
    # Start the API
    api_proc = subprocess.Popen([sys.executable, "app/api_runners/run_api.py"])
    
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