# We run our complete proof-of-concept verification suite here without needing pytest,
# checking our folder structures and testing core FastAPI endpoints directly.

import os
import sys
import time
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure the root project directory is in sys.path for clean namespace package imports
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# ANSI Color Codes for beautiful terminal reporting
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"

class POCTestResults:
    def __init__(self):
        self.passed = []
        self.failed = []

results = POCTestResults()

def log_section(title: str):
    print(f"\n{BOLD}{CYAN}=== {title} ==={RESET}")

def assert_check(name: str, condition: bool, err_msg: str = ""):
    if condition:
        print(f"  [{GREEN}PASS{RESET}] {name}")
        results.passed.append(name)
    else:
        print(f"  [{RED}FAIL{RESET}] {name} - {err_msg}")
        results.failed.append(f"{name}: {err_msg}")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1: Structural Integrity & Tree Detection
# ─────────────────────────────────────────────────────────────────────────────

def run_structural_checks():
    log_section("PHASE 1: Structural Integrity & Tree Detection")
    
    # 1. Essential Directories
    directories = [
        "backend",
        "backend/controllers",
        "backend/infrastructure",
        "backend/ml",
        "backend/models",
        "backend/scripts",
        "backend/services",
        "backend/views",
        "frontend",
        "frontend/static",
        "frontend/templates",
    ]
    for d in directories:
        path = ROOT_DIR / d
        assert_check(f"Directory exists: {d}", path.is_dir(), f"Missing directory: {d}")

    # 2. Essential Files
    files = [
        "app.py",
        ".env",
        "data/electricity_model_gb.pkl",
    ]
    for f in files:
        path = ROOT_DIR / f
        assert_check(f"File exists: {f}", path.is_file(), f"Missing file: {f}")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2: Core Application & Module Verification
# ─────────────────────────────────────────────────────────────────────────────

def run_application_checks():
    log_section("PHASE 2: Core Application & Module Verification")

    # Import FastAPI app
    try:
        from run_api import app
        import backend.core.middleware as mw
        
        # Override DB readiness for testing if needed
        # We can trigger the lifespan manually via TestClient
        client = TestClient(app)
        assert_check("FastAPI App Boot", True)
    except Exception as e:
        assert_check("FastAPI App Boot", False, str(e))
        return

    # Use context manager to trigger lifespan events
    with client:
        # Test 1: Health Check Endpoint
        try:
            resp = client.get("/api/health")
            data = resp.json() if resp.text else {}
            assert_check("Health Check Endpoint", resp.status_code in (200, 503) and data.get("status") in ("healthy", "degraded", "ok"))
        except Exception as e:
            assert_check("Health Check Endpoint", False, str(e))

        # Test 2: Auth Guard & Protected Routes
        try:
            # Unauthenticated request to protected route should fail or redirect
            resp = client.get("/api/electricity/model-status")
            assert_check("Auth Guard (Unauthenticated Rejection)", resp.status_code in (401, 503))

            # Mock authentication dependency
            from backend.infrastructure.auth_guard import require_auth
            from backend.models.user import User
            app.dependency_overrides[require_auth] = lambda: User(id=1, username="test")
            
            resp = client.get("/api/electricity/model-status")
            assert_check("Auth Guard (Authenticated Access)", resp.status_code in (200, 503))
        except Exception as e:
            assert_check("Auth Guard Verification", False, str(e))

        # Test 3: Electricity Model Service & Status
        try:
            from backend.services.electricity_model_service import ElectricityModelService
            em = ElectricityModelService()
            info = em.get_model_info()
            assert_check("ElectricityModelService Loading & Metadata", isinstance(info, dict) and "model_type" in info)
        except Exception as e:
            assert_check("ElectricityModelService Loading & Metadata", False, str(e))

        # Test 3b: Dataclass Serialization Verification
        try:
            from backend.services.electricity_model_service import PredictionResponse, ModelMetricsPayload, ArtifactInfoPayload
            res = PredictionResponse(
                success=True,
                predicted_load_mw=500.0,
                metrics=ModelMetricsPayload(model_r2=0.95, model_metrics_available=True, model_metrics_status="available"),
                artifact_info=ArtifactInfoPayload(model_type="gb", model_region="Tokyo", model_path="test.pkl")
            )
            res_dict = res.to_dict()
            shape_ok = (
                isinstance(res_dict, dict)
                and res_dict.get("success") is True
                and res_dict.get("predicted_load_mw") == 500.0
                and "degraded_mode" not in res_dict
                and "degraded_reasons" not in res_dict
            )
            assert_check("Dataclass Serialization (asdict)", shape_ok, "Lean response shape violated")
        except Exception as e:
            assert_check("Dataclass Serialization (asdict)", False, str(e))

        # Test 4: LangGraph Orchestration Baseline Check
        try:
            resp = client.post("/api/forecast/electricity", json={"location": "Tokyo", "days": 3})
            
            # LangGraph is mandatory; on success we require a lean response without degraded metadata fields.
            if resp.status_code == 500:
                data = resp.json() if resp.text else {}
                err_text = data.get("detail", {}).get("error", "") if isinstance(data.get("detail"), dict) else str(data.get("detail", ""))
                if "LangGraph is required" in err_text:
                    assert_check("LangGraph Orchestration Flow", False, "LangGraph unconfigured")
                else:
                    assert_check("LangGraph Orchestration Flow", False, f"Unexpected 500 error: {err_text}")
            elif resp.status_code == 200:
                data = resp.json() if resp.text else {}
                shape_ok = (
                    isinstance(data, dict)
                    and data.get("success") is True
                    and "degraded_mode" not in data
                    and "degraded_reasons" not in data
                    and "data_quality_notes" not in data
                )
                assert_check("LangGraph Orchestration Flow", shape_ok, "Lean orchestration response shape violated")
            else:
                assert_check("LangGraph Orchestration Flow", False, f"Unexpected status code: {resp.status_code}")
        except Exception as e:
            assert_check("LangGraph Orchestration Flow", False, str(e))
        finally:
            # Clear dependency overrides
            app.dependency_overrides.clear()

        # Test 5: ML Observability Service
        try:
            from backend.infrastructure.ml_observability import MLObservabilityService
            obs = MLObservabilityService()
            trace = obs.start_trace("Tokyo", 3, "ensemble")
            assert_check("MLObservabilityService Start Trace", trace is not None and trace.trace_id)
            
            obs.end_trace(trace, success=True, result={"prediction": "100 MW"})
            metrics = obs.get_dashboard_metrics()
            assert_check("MLObservabilityService End Trace & Metrics", isinstance(metrics, dict) and "summary" in metrics)
        except Exception as e:
            assert_check("MLObservabilityService Verification", False, str(e))

        # Test 6: Strict-Mean Weather Policy
        try:
            from backend.scripts.synthetic_weather import generate_day_features

            may_day0 = generate_day_features(5, 0)
            may_day4 = generate_day_features(5, 4)

            assert_check(
                "Strict Mean Weather Policy (same month, same weather)",
                may_day0 == may_day4,
                "Weather values vary by day_offset; strict-mean policy not active",
            )
        except Exception as e:
            assert_check("Strict Mean Weather Policy", False, str(e))

        # Test 7: Auth Flows (Signup & Login)
        try:
            import time
            timestamp = int(time.time())
            test_username = f"testuser_{timestamp}"
            test_email = f"test{timestamp}@example.com"
            test_pass = "secure123"
            from backend.services.auth_service import AuthService

            original_authenticate = AuthService.authenticate_user
            original_register = AuthService.register_user

            def fail_authenticate(*args, **kwargs):
                raise AssertionError("AuthService.authenticate_user should not be called for invalid login form input")

            def fail_register(*args, **kwargs):
                raise AssertionError("AuthService.register_user should not be called for invalid signup form input")

            try:
                AuthService.authenticate_user = staticmethod(fail_authenticate)
                resp = client.post(
                    "/auth/login",
                    data={
                        "username_or_email": "ab",
                        "password": test_pass,
                    },
                    follow_redirects=False,
                )
                assert_check(
                    "Auth Flow: WTForms blocks invalid login before service call",
                    resp.status_code == 200 and "Field must be between 3 and 80 characters long." in resp.text,
                    f"Unexpected login validation response: {resp.status_code}",
                )

                AuthService.register_user = staticmethod(fail_register)
                resp = client.post(
                    "/auth/signup",
                    data={
                        "username": test_username,
                        "email": test_email,
                        "password": test_pass,
                        "confirm_password": test_pass,
                    },
                    follow_redirects=False,
                )
                assert_check(
                    "Auth Flow: WTForms blocks signup without terms before service call",
                    resp.status_code == 200 and "This field is required." in resp.text,
                    f"Unexpected signup validation response: {resp.status_code}",
                )
            finally:
                AuthService.authenticate_user = original_authenticate
                AuthService.register_user = original_register

            # Signup
            resp = client.post(
                "/auth/signup",
                data={
                    "username": test_username,
                    "email": test_email,
                    "password": test_pass,
                    "confirm_password": test_pass,
                    "agree_terms": "y",
                },
                follow_redirects=False
            )
            # Should redirect to dashboard on success
            assert_check("Auth Flow: POST /auth/signup", resp.status_code == 303 and "/auth/dashboard" in resp.headers.get("location", ""), f"Signup failed: {resp.status_code}")

            # Clear cookies to simulate a fresh session
            client.cookies.clear()

            # Login
            resp = client.post(
                "/auth/login",
                data={
                    "username_or_email": test_username,
                    "password": test_pass,
                },
                follow_redirects=False
            )
            assert_check("Auth Flow: POST /auth/login", resp.status_code == 303 and "/auth/dashboard" in resp.headers.get("location", ""), f"Login failed: {resp.status_code}")
            
            # Check protected page access
            resp = client.get(resp.headers.get("location", "/auth/dashboard"))
            assert_check("Auth Flow: Dashboard Access", resp.status_code == 200)

        except Exception as e:
            assert_check("Auth Flow Verification", False, str(e))

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3: Clean Terminal Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_summary():
    log_section("PHASE 3: POC Test Runner Summary")
    
    total = len(results.passed) + len(results.failed)
    print(f"Total Checks Executed: {BOLD}{total}{RESET}\n")
    
    print(f"  {GREEN}* Passed Checks:   {len(results.passed)}{RESET}")
    print(f"  {RED}* Failed Checks:   {len(results.failed)}{RESET}\n")
        
    if results.failed:
        print(f"{RED}{BOLD}Failure Details:{RESET}")
        for item in results.failed:
            print(f"  - {item}")
        print(f"\n{BOLD}{RED}STATUS: FAILED{RESET}")
        sys.exit(1)
    else:
        print(f"{BOLD}{GREEN}STATUS: SUCCESS (All POC checks operating as expected){RESET}")
        sys.exit(0)

if __name__ == "__main__":
    print(f"{BOLD}{CYAN}Starting Standalone Custom Test Runner...{RESET}")
    start_time = time.time()
    
    run_structural_checks()
    run_application_checks()
    
    elapsed = time.time() - start_time
    print(f"\nExecution completed in {elapsed:.2f}s")
    print_summary()
