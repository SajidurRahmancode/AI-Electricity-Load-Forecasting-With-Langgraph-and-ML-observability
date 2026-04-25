import requests
import time
import random
import sys

BASE_URL = "http://localhost:5000"

def main():
    print("Waiting for Flask server to boot and warm up models (may take 15-20 seconds)...")
    for _ in range(60):
        try:
            res = requests.get(f"{BASE_URL}/health", timeout=2)
            if res.status_code == 200:
                print("Server is UP and responding!")
                break
        except requests.exceptions.RequestException:
            time.sleep(1)
            print(".", end="", flush=True)
    else:
        print("Server did not start in time. Exiting.")
        sys.exit(1)

    print("\n")

    rnd = random.randint(10000, 99999)
    email = f"liveuser{rnd}@example.com"
    password = email

    print(f"--- 1. Testing Signup with Password = Email ({email}) ---")
    signup_payload = {
        "username": f"liveuser{rnd}",
        "email": email,
        "password": password
    }
    # Using /auth/api/signup which matches our API architecture
    r1 = requests.post(f"{BASE_URL}/auth/api/signup", json=signup_payload)
    print(f"Signup Status: {r1.status_code}")
    if r1.status_code == 201:
        print("Signup successful.")
    else:
        print(f"Signup failed: {r1.text}")

    print(f"\n--- 2. Testing Login with Same Credentials ---")
    login_payload = {
        "username": email, # The login payload expects 'username' parameter which is actually mapped to username_or_email internally in auth.py
        "password": password
    }
    # The backend route is /auth/api/login
    r2 = requests.post(f"{BASE_URL}/auth/api/login", json=login_payload)
    print(f"Login Status: {r2.status_code}")

    if r2.status_code != 200:
        print(f"Login failed: {r2.text}")
        sys.exit(1)

    print("Login successful.")
    token = r2.json().get("access_token")
    headers = {"Authorization": f"Bearer {token}"}

    print(f"\n--- 3. Testing Protected Features ---")

    print("Testing MLOps Monitoring Dashboard...")
    r_dash = requests.get(f"{BASE_URL}/api/monitoring/dashboard", headers=headers)
    print(f" Dashboard Status: {r_dash.status_code} | Sample: {r_dash.text[:60]}...")

    print("Testing Scraper Job Status Endpoint...")
    r_scrape = requests.get(f"{BASE_URL}/api/scraper/status", headers=headers)
    print(f" Scraper Status: {r_scrape.status_code} | Sample: {r_scrape.text[:60]}...")

    print("Testing Electricity Load Forecast Generation (Tokyo)...")
    r_cast = requests.get(f"{BASE_URL}/api/forecast/electricity?prefecture=tokyo", headers=headers)
    print(f" Forecast Status: {r_cast.status_code} | Sample: {r_cast.text[:60]}...")

    print("\n--- Summary ---")
    if r1.status_code == 201 and r2.status_code == 200 and r_dash.status_code == 200 and r_cast.status_code == 200:
        print("All E2E live tests passed successfully against XAMPP database!")
    else:
        print("Some tests failed. Please review the logs above.")


if __name__ == "__main__":
    main()
