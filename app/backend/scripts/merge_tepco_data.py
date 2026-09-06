import glob
import os
import sys
from pathlib import Path
import pandas as pd
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from app.backend.infrastructure.holiday_calendar import is_major_public_holiday_window
from app.backend.scripts.synthetic_weather import generate_day_features

def get_season(month: int) -> str:
    if month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    elif month in [9, 10, 11]:
        return "Autumn"
    else:
        return "Winter"

def main():
    base_dir = Path(os.path.abspath(__file__)).parent.parent.parent
    data_dir = base_dir / "data" / "tepco real data"
    output_file = base_dir / "data" / "tepco_real_multiyear.csv"

    files = glob.glob(str(data_dir / "*_power_usage.csv"))
    if not files:
        print(f"No CSV files found in {data_dir}")
        return

    print(f"Found {len(files)} daily files. Merging...")
    
    all_data = []
    
    for f in files:
        try:
            with open(f, 'r', encoding='shift-jis') as file:
                lines = file.readlines()
                
            start_idx = -1
            for i, line in enumerate(lines):
                # Look for the header of the hourly table
                if line.startswith("DATE,TIME"):
                    start_idx = i
                    break
                    
            if start_idx != -1:
                data_lines = []
                for line in lines[start_idx+1:]:
                    if line.strip() == "":
                        break
                    data_lines.append(line.strip().split(','))
                
                df_daily = pd.DataFrame(data_lines, columns=[
                    "DATE", "TIME", "Real_Used_Volume", "Forecast_MW", "Utilization_Pct", "Gen_Capacity"
                ])
                all_data.append(df_daily)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    if all_data:
        merged_df = pd.concat(all_data, ignore_index=True)
        
        # Combine DATE and TIME into Datetime
        merged_df["Datetime"] = pd.to_datetime(merged_df["DATE"] + " " + merged_df["TIME"])
        
        # Convert values to numeric
        for col in ["Real_Used_Volume", "Forecast_MW", "Utilization_Pct", "Gen_Capacity"]:
            merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
            
        # TEPCO data is in 10k kW. Multiply by 10 to get MW.
        merged_df["Real_Used_Volume"] = merged_df["Real_Used_Volume"] * 10
        merged_df["TEPCO_Forecast_MW"] = merged_df["Forecast_MW"] * 10
        merged_df["Gen_Capacity(MW)"] = merged_df["Gen_Capacity"] * 10
        merged_df["TEPCO_Utilization_Pct"] = merged_df["Utilization_Pct"]
        
        # Add basic calendar features
        merged_df["Day_of_Week"] = merged_df["Datetime"].dt.day_name()
        merged_df["Is_Weekend"] = merged_df["Datetime"].dt.dayofweek.isin([5, 6]).astype(int)
        merged_df["Is_Holiday"] = merged_df["Datetime"].dt.date.apply(
            lambda d: 1 if is_major_public_holiday_window(d) else 0
        )
        merged_df["Season"] = merged_df["Datetime"].dt.month.apply(get_season)
        merged_df["Plant_Area"] = "Tokyo"
        merged_df["Planned_Outage(MW)"] = 0.0
        
        # Backfill synthetic weather for training
        print("Backfilling synthetic weather data...")
        weather_records = []
        for dt in merged_df["Datetime"]:
            wf = generate_day_features(dt.month, dt.day)
            weather_records.append({
                "Forecast_Temperature(°C)": wf["forecast_temp"],
                "Forecast_Humidity(%)": wf["forecast_humidity"],
                "Forecast_Solar(kWh/m²/day)": wf["forecast_solar"],
                "Forecast_WindSpeed(m/s)": wf["forecast_wind"],
                "Forecast_Rainfall(mm)": wf["forecast_rain"],
                "Forecast_CloudCover(0-10)": wf["forecast_cloud"],
            })
        
        weather_df = pd.DataFrame(weather_records)
        final_df = pd.concat([merged_df, weather_df], axis=1)
        
        # Reorder and filter columns to match tepco_real_multiyear.csv approximately
        final_cols = [
            "Datetime", "Real_Used_Volume", 
            "Forecast_Temperature(°C)", "Forecast_Humidity(%)", 
            "Forecast_Solar(kWh/m²/day)", "Forecast_WindSpeed(m/s)", 
            "Forecast_Rainfall(mm)", "Forecast_CloudCover(0-10)", 
            "Day_of_Week", "Plant_Area", "Gen_Capacity(MW)", 
            "Planned_Outage(MW)", "TEPCO_Forecast_MW", 
            "TEPCO_Utilization_Pct", "Is_Weekend", "Is_Holiday", "Season"
        ]
        
        final_df = final_df[[c for c in final_cols if c in final_df.columns]]
        
        final_df.to_csv(output_file, index=False)
        print(f"Success! Merged {len(files)} files into {output_file} with {len(final_df)} rows.")
        print("You can now train using: python backend/ml/train_electricity_model.py")
    else:
        print("No valid data found to merge.")

if __name__ == "__main__":
    main()
