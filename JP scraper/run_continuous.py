#!/usr/bin/env python3

"""
Usage:
python jma_weather_scraper.py continuous

Files generated:
- jma_weather_data_YYYYMMDD_HHMMSS.csv (basic data with timestamp)
- jma_weather_interpreted_YYYYMMDD_HHMMSS.csv (enhanced data with timestamp)
- jma_weather_latest.csv (always contains the most recent data)
"""

import subprocess
import sys

def main():
    print("="*60)
    print("JMA Weather Continuous Monitoring")
    print("="*60)
    print("This will start continuous weather data collection every 30 minutes")
    print("Press Ctrl+C at any time to stop monitoring")
    print("")
    
    try:
        # Run the main scraper in continuous mode
        subprocess.run([sys.executable, "jma_weather_scraper.py", "continuous"])
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user")
    except Exception as e:
        print(f"Error running continuous monitoring: {e}")

if __name__ == "__main__":
    main()