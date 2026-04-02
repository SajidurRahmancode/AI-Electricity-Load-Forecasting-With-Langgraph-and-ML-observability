import requests
import pandas as pd
import numpy as np
import json
import time
from datetime import datetime

# Weather Code Dictionary for JMA codes
JMA_WEATHER_CODES = {
    100: "晴れ (Sunny)",
    101: "晴れ時々くもり (Sunny, partly cloudy)",
    102: "晴れ一時雨 (Sunny with occasional rain)", 
    103: "晴れ時々雨 (Sunny, sometimes rainy)",
    104: "晴れ一時雪 (Sunny with occasional snow)",
    105: "晴れ時々雪 (Sunny, sometimes snowy)",
    106: "晴れ一時雨か雪 (Sunny with occasional rain or snow)",
    107: "晴れ時々雨か雪 (Sunny, sometimes rain or snow)",
    108: "晴れ一時雨か雷雨 (Sunny with occasional rain or thunderstorm)",
    110: "晴れ後時々くもり (Sunny then partly cloudy)",
    111: "晴れ後くもり (Sunny then cloudy)",
    112: "晴れ後一時雨 (Sunny then occasional rain)",
    113: "晴れ後時々雨 (Sunny then sometimes rainy)",
    114: "晴れ後雨 (Sunny then rainy)",
    115: "晴れ後一時雪 (Sunny then occasional snow)",
    116: "晴れ後時々雪 (Sunny then sometimes snowy)",
    117: "晴れ後雪 (Sunny then snowy)",
    118: "晴れ後雨か雪 (Sunny then rain or snow)",
    119: "晴れ後雨か雷雨 (Sunny then rain or thunderstorm)",
    200: "くもり (Cloudy)",
    201: "くもり時々晴れ (Cloudy, sometimes sunny)",
    202: "くもり一時雨 (Cloudy with occasional rain)",
    203: "くもり時々雨 (Cloudy, sometimes rainy)",
    204: "くもり一時雪 (Cloudy with occasional snow)",
    205: "くもり時々雪 (Cloudy, sometimes snowy)",
    206: "くもり一時雨か雪 (Cloudy with occasional rain or snow)",
    207: "くもり時々雨か雪 (Cloudy, sometimes rain or snow)",
    208: "くもり一時雨か雷雨 (Cloudy with occasional rain or thunderstorm)",
    209: "霧 (Fog)",
    210: "くもり後時々晴れ (Cloudy then sometimes sunny)",
    211: "くもり後晴れ (Cloudy then sunny)",
    212: "くもり後一時雨 (Cloudy then occasional rain)",
    213: "くもり後時々雨 (Cloudy then sometimes rainy)",
    214: "くもり後雨 (Cloudy then rainy)",
    215: "くもり後一時雪 (Cloudy then occasional snow)",
    216: "くもり後時々雪 (Cloudy then sometimes snowy)",
    217: "くもり後雪 (Cloudy then snowy)",
    218: "くもり後雨か雪 (Cloudy then rain or snow)",
    219: "くもり後雨か雷雨 (Cloudy then rain or thunderstorm)",
    300: "雨 (Rainy)",
    301: "雨時々晴れ (Rainy, sometimes sunny)",
    302: "雨時々止む (Rainy, sometimes stopping)",
    303: "雨時々雪 (Rainy, sometimes snowy)",
    304: "雨か雪 (Rain or snow)",
    306: "大雨 (Heavy rain)",
    308: "雨で雷を伴う (Rainy with thunder)",
    309: "雨一時雪 (Rainy with occasional snow)",
    311: "雨後晴れ (Rainy then sunny)",
    313: "雨後くもり (Rainy then cloudy)",
    314: "雨後時々雪 (Rainy then sometimes snowy)",
    315: "雨後雪 (Rainy then snowy)",
    316: "雨か雪後晴れ (Rain or snow then sunny)",
    317: "雨か雪後くもり (Rain or snow then cloudy)",
    400: "雪 (Snowy)",
    401: "雪時々晴れ (Snowy, sometimes sunny)",
    402: "雪時々止む (Snowy, sometimes stopping)",
    403: "雪時々雨 (Snowy, sometimes rainy)",
    405: "大雪 (Heavy snow)",
    406: "風雪強い (Strong wind and snow)",
    407: "暴風雪 (Blizzard)",
    409: "雪一時雨 (Snowy with occasional rain)",
    411: "雪後晴れ (Snowy then sunny)",
    413: "雪後くもり (Snowy then cloudy)",
    414: "雪後雨 (Snowy then rainy)",
    420: "みぞれ (Sleet)",
    421: "みぞれ時々雪 (Sleet, sometimes snowy)",
    422: "みぞれ後雪 (Sleet then snowy)",
    423: "みぞれ時々雨 (Sleet, sometimes rainy)",
    424: "みぞれ後雨 (Sleet then rainy)"
}

def comprehensive_jma_scraper(prefecture_code, prefecture_name):
    # prefecture_code means city code for JMA website
   
    url = f"https://www.jma.go.jp/bosai/forecast/data/forecast/{prefecture_code}.json"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if not data or not isinstance(data, list):
            return pd.DataFrame()
        
        all_records = []
        
        # Area name mapping dictionary - maps temperature area names to weather area names
        area_mapping = {
            '東京': '東京地方',
            '大島': '伊豆諸島北部', 
            '八丈島': '伊豆諸島南部',
            '父島': '小笠原諸島',
            '横浜': '神奈川県',
            '千葉': '千葉県',
            '水戸': '茨城県',
            '熊谷': '埼玉県',
        }
        
        # ==================== PROCESS ITEM 0 (Short-term forecast) ====================
        if len(data) > 0:
            main_forecast = data[0]
            time_series = main_forecast.get('timeSeries', [])
            
            # Dictionary to combine data by area and time
            forecast_data = {}
            
            # Process Time Series 0: Weather codes, descriptions, wind, waves
            if len(time_series) > 0:
                series_0 = time_series[0]
                time_defines_0 = series_0.get('timeDefines', [])
                areas_0 = series_0.get('areas', [])
                
                for area in areas_0:
                    area_name = area.get('area', {}).get('name', 'Unknown')
                    area_code = area.get('area', {}).get('code', 'Unknown')
                    
                    weather_codes = area.get('weatherCodes', [])
                    weathers = area.get('weathers', [])
                    winds = area.get('winds', [])
                    waves = area.get('waves', [])
                    
                    for i, time_define in enumerate(time_defines_0):
                        key = f"{area_name}_{area_code}_{time_define}"
                        
                        if key not in forecast_data:
                            forecast_data[key] = {
                                'prefecture': prefecture_name,
                                'area_name': area_name,
                                'area_code': area_code,
                                'forecast_time': time_define,
                                'weather_code': weather_codes[i] if i < len(weather_codes) else None,
                                'weather_description': weathers[i] if i < len(weathers) else None,
                                'wind': winds[i] if i < len(winds) else None,
                                'wave': waves[i] if i < len(waves) else None,
                                'precipitation_prob': None,
                                'temperature': None,
                                'temp_min': None,
                                'temp_max': None
                            }
            
            # Process Time Series 1: Precipitation probability
            if len(time_series) > 1:
                series_1 = time_series[1]
                time_defines_1 = series_1.get('timeDefines', [])
                areas_1 = series_1.get('areas', [])
                
                for area in areas_1:
                    area_name = area.get('area', {}).get('name', 'Unknown')
                    area_code = area.get('area', {}).get('code', 'Unknown')
                    pops = area.get('pops', [])
                    
                    for i, time_define in enumerate(time_defines_1):
                        key = f"{area_name}_{area_code}_{time_define}"
                        
                        if key not in forecast_data:
                            forecast_data[key] = {
                                'prefecture': prefecture_name,
                                'area_name': area_name,
                                'area_code': area_code,
                                'forecast_time': time_define,
                                'weather_code': None,
                                'weather_description': None,
                                'wind': None,
                                'wave': None,
                                'precipitation_prob': None,
                                'temperature': None,
                                'temp_min': None,
                                'temp_max': None
                            }
                        
                        if i < len(pops) and pops[i] is not None:
                            forecast_data[key]['precipitation_prob'] = pops[i]
            
            # Process Time Series 2: Current temperatures (WITH AREA MAPPING)
            if len(time_series) > 2:
                series_2 = time_series[2]
                time_defines_2 = series_2.get('timeDefines', [])
                areas_2 = series_2.get('areas', [])
                
                for area in areas_2:
                    temp_area_name = area.get('area', {}).get('name', 'Unknown')
                    temp_area_code = area.get('area', {}).get('code', 'Unknown')
                    
                    mapped_area_name = area_mapping.get(temp_area_name, temp_area_name)
                    
                    temps = area.get('temps', [])
                    
                    for i, time_define in enumerate(time_defines_2):
                        key = f"{mapped_area_name}_{temp_area_code}_{time_define}"
                        
                        alt_key = f"{temp_area_name}_{temp_area_code}_{time_define}"
                        
                        target_key = key if key in forecast_data else alt_key
                        
                        if target_key not in forecast_data:
                            forecast_data[target_key] = {
                                'prefecture': prefecture_name,
                                'area_name': mapped_area_name,  
                                'area_code': temp_area_code,
                                'forecast_time': time_define,
                                'weather_code': None,
                                'weather_description': None,
                                'wind': None,
                                'wave': None,
                                'precipitation_prob': None,
                                'temperature': None,
                                'temp_min': None,
                                'temp_max': None
                            }
                        
                        if i < len(temps) and temps[i] is not None:
                            forecast_data[target_key]['temperature'] = temps[i]
        
        # ==================== PROCESS ITEM 1 (Extended forecast) ====================
        if len(data) > 1:
            extended_forecast = data[1]
            extended_series = extended_forecast.get('timeSeries', [])
            
            # Process extended temperature data (min/max temps) WITH AREA MAPPING!
            if len(extended_series) > 1:
                temp_series = extended_series[1]
                time_defines_temp = temp_series.get('timeDefines', [])
                areas_temp = temp_series.get('areas', [])
                
                for area in areas_temp:
                    temp_area_name = area.get('area', {}).get('name', 'Unknown')
                    temp_area_code = area.get('area', {}).get('code', 'Unknown')
                    
                    # Map temperature area name to weather area name
                    mapped_area_name = area_mapping.get(temp_area_name, temp_area_name)
                    
                    temps_min = area.get('tempsMin', [])
                    temps_max = area.get('tempsMax', [])
                    
                    for i, time_define in enumerate(time_defines_temp):
                        # Use MAPPED area name for matching
                        key = f"{mapped_area_name}_{temp_area_code}_{time_define}"
                        alt_key = f"{temp_area_name}_{temp_area_code}_{time_define}"
                        
                        target_key = key if key in forecast_data else alt_key
                        
                        if target_key not in forecast_data:
                            forecast_data[target_key] = {
                                'prefecture': prefecture_name,
                                'area_name': mapped_area_name,
                                'area_code': temp_area_code,
                                'forecast_time': time_define,
                                'weather_code': None,
                                'weather_description': None,
                                'wind': None,
                                'wave': None,
                                'precipitation_prob': None,
                                'temperature': None,
                                'temp_min': None,
                                'temp_max': None
                            }
                        
                        if i < len(temps_min) and temps_min[i] is not None:
                            forecast_data[target_key]['temp_min'] = temps_min[i]
                        if i < len(temps_max) and temps_max[i] is not None:
                            forecast_data[target_key]['temp_max'] = temps_max[i]
            
            # Process extended weather codes and precipitation
            if len(extended_series) > 0:
                ext_weather_series = extended_series[0]
                time_defines_ext = ext_weather_series.get('timeDefines', [])
                areas_ext = ext_weather_series.get('areas', [])
                
                for area in areas_ext:
                    area_name = area.get('area', {}).get('name', 'Unknown')
                    area_code = area.get('area', {}).get('code', 'Unknown')
                    
                    weather_codes_ext = area.get('weatherCodes', [])
                    pops_ext = area.get('pops', [])
                    
                    for i, time_define in enumerate(time_defines_ext):
                        key = f"{area_name}_{area_code}_{time_define}"
                        
                        if key not in forecast_data:
                            forecast_data[key] = {
                                'prefecture': prefecture_name,
                                'area_name': area_name,
                                'area_code': area_code,
                                'forecast_time': time_define,
                                'weather_code': None,
                                'weather_description': None,
                                'wind': None,
                                'wave': None,
                                'precipitation_prob': None,
                                'temperature': None,
                                'temp_min': None,
                                'temp_max': None
                            }
                        
                        # Fill extended forecast data (don't overwrite existing short-term data)
                        if forecast_data[key]['weather_code'] is None and i < len(weather_codes_ext):
                            forecast_data[key]['weather_code'] = weather_codes_ext[i]
                        if forecast_data[key]['precipitation_prob'] is None and i < len(pops_ext) and pops_ext[i] is not None:
                            forecast_data[key]['precipitation_prob'] = pops_ext[i]
        
        # Converting to DataFrame
        for key, record in forecast_data.items():
            record['retrieved_at'] = datetime.now().isoformat()
            all_records.append(record)
        
        return pd.DataFrame(all_records)
        
    except Exception as e:
        print(f"Error fetching data for {prefecture_name}: {e}")
        return pd.DataFrame()

def scrape_multiple_prefectures():
    """
    Scrape weather data for multiple Japanese prefectures
    Returns a combined DataFrame with all city-wise weather data
    """
    
    # Major Japanese prefectures with their JMA area codes
    prefecture_codes = {
        "Tokyo": "130000",
        "Osaka": "270000", 
        "Hokkaido": "016000",
        "Okinawa": "471000",
        "Aichi": "230000",
        "Fukuoka": "400000",
        "Hiroshima": "340000",
        "Miyagi": "040000",
        "Kanagawa": "140000",
        "Saitama": "110000",
        "Chiba": "120000",
        "Kyoto": "260000",
        "Hyogo": "280000",
        "Shizuoka": "220000",
        "Ibaraki": "080000"
    }
    
    all_dataframes = []
    
    print(f"Scraping weather data for {len(prefecture_codes)} prefectures...")
    
    for prefecture_name, code in prefecture_codes.items():
        print(f"Processing {prefecture_name}...")
        try:
            df = comprehensive_jma_scraper(code, prefecture_name)
            if not df.empty:
                all_dataframes.append(df)
                print(f"  ✓ Retrieved {len(df)} records")
            else:
                print(f"  ✗ No data retrieved")
        except Exception as e:
            print(f"  ✗ Error: {e}")
        
        # Be polite to the server
        time.sleep(1)
    
    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()

def process_and_save_data(df, filename="jma_weather_data.csv"):
    """
    Process the raw weather data and save to CSV
    """
    if df.empty:
        print("No data to process")
        return
    
    # Data processing
    processed_df = df.copy()
    
    # Convert temperature strings to numeric (handle the degree symbol)
    temp_columns = ['temperature', 'temp_min', 'temp_max']
    for col in temp_columns:
        if col in processed_df.columns:
            # Remove degree symbols and convert to numeric
            processed_df[col] = processed_df[col].astype(str).str.replace('°C', '', regex=False)
            processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce')
    
    # Convert precipitation probability to numeric
    if 'precipitation_prob' in processed_df.columns:
        processed_df['precipitation_prob'] = pd.to_numeric(processed_df['precipitation_prob'], errors='coerce')
    
    # Parse forecast datetime
    processed_df['forecast_date'] = pd.to_datetime(processed_df['forecast_time']).dt.date
    processed_df['forecast_hour'] = pd.to_datetime(processed_df['forecast_time']).dt.hour
    
    # Add summary statistics
    print("\n=== Data Summary ===")
    print(f"Total records: {len(processed_df)}")
    print(f"Prefectures: {processed_df['prefecture'].nunique()}")
    print(f"Areas: {processed_df['area_name'].nunique()}")
    print(f"Date range: {processed_df['forecast_date'].min()} to {processed_df['forecast_date'].max()}")
    
    # Save to CSV
    processed_df.to_csv(filename, index=False, encoding='utf-8-sig')  # utf-8-sig for proper Excel handling
    print(f"\nData saved to: {filename}")
    
    return processed_df

def process_and_append_data(df, filename="jma_weather_continuous.csv"):
    """
    Process the raw weather data and append to continuous CSV file
    """
    if df.empty:
        print("No data to process")
        return
    
    # Data processing (same as process_and_save_data)
    processed_df = df.copy()
    
    # Add collection timestamp to track when data was scraped
    processed_df['collection_timestamp'] = datetime.now().isoformat()
    processed_df['collection_cycle'] = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Convert temperature strings to numeric (handle the degree symbol)
    temp_columns = ['temperature', 'temp_min', 'temp_max']
    for col in temp_columns:
        if col in processed_df.columns:
            processed_df[col] = processed_df[col].astype(str).str.replace('°C', '', regex=False)
            processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce')
    
    # Convert precipitation probability to numeric
    if 'precipitation_prob' in processed_df.columns:
        processed_df['precipitation_prob'] = pd.to_numeric(processed_df['precipitation_prob'], errors='coerce')
    
    # Parse forecast datetime
    processed_df['forecast_date'] = pd.to_datetime(processed_df['forecast_time']).dt.date
    processed_df['forecast_hour'] = pd.to_datetime(processed_df['forecast_time']).dt.hour
    
    # Add summary statistics
    print("\n=== Data Summary ===")
    print(f"Total records: {len(processed_df)}")
    print(f"Prefectures: {processed_df['prefecture'].nunique()}")
    print(f"Areas: {processed_df['area_name'].nunique()}")
    print(f"Date range: {processed_df['forecast_date'].min()} to {processed_df['forecast_date'].max()}")
    
    # Check if file exists to decide whether to write header
    import os
    file_exists = os.path.exists(filename)
    
    # Append to CSV (or create if doesn't exist)
    processed_df.to_csv(filename, mode='a', header=not file_exists, index=False, encoding='utf-8-sig')
    
    if file_exists:
        print(f"\n✓ Data appended to: {filename}")
        # Show total records in file
        try:
            total_df = pd.read_csv(filename)
            unique_cycles = total_df['collection_cycle'].nunique() if 'collection_cycle' in total_df.columns else "Unknown"
            print(f"  Total records in file: {len(total_df)}")
            print(f"  Total collection cycles: {unique_cycles}")
        except Exception as e:
            print(f"  Could not read total count: {e}")
    else:
        print(f"\n✓ New continuous file created: {filename}")
    
    return processed_df

def append_interpreted_data(df, filename="jma_weather_continuous_interpreted.csv"):
    """
    Append interpreted weather data to continuous CSV file
    """
    if df.empty:
        print("No interpreted data to append")
        return
    
    # Add collection metadata if not already present
    if 'collection_timestamp' not in df.columns:
        df = df.copy()
        df['collection_timestamp'] = datetime.now().isoformat()
        df['collection_cycle'] = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Check if file exists to decide whether to write header
    import os
    file_exists = os.path.exists(filename)
    
    # Append to CSV (or create if doesn't exist)
    df.to_csv(filename, mode='a', header=not file_exists, index=False, encoding='utf-8-sig')
    
    if file_exists:
        print(f"✓ Interpreted data appended to: {filename}")
        # Show total records in file
        try:
            total_df = pd.read_csv(filename)
            unique_cycles = total_df['collection_cycle'].nunique() if 'collection_cycle' in total_df.columns else "Unknown"
            print(f"  Total interpreted records: {len(total_df)}")
            print(f"  Total collection cycles: {unique_cycles}")
        except Exception as e:
            print(f"  Could not read total count: {e}")
    else:
        print(f"✓ New continuous interpreted file created: {filename}")
    
    # Also update the latest version for compatibility
    try:
        latest_filename = "jma_weather_latest.csv"
        df.to_csv(latest_filename, index=False, encoding='utf-8-sig')
        print(f"✓ Latest data updated: {latest_filename}")
    except Exception as e:
        print(f"Warning: Could not update latest file: {e}")

def add_weather_interpretations(df):
    """Add human-readable weather interpretations to the dataframe"""
    df_copy = df.copy()
    
    # Add weather code interpretation
    df_copy['weather_code_int'] = pd.to_numeric(df_copy['weather_code'], errors='coerce')
    df_copy['weather_interpretation'] = df_copy['weather_code_int'].map(JMA_WEATHER_CODES)
    
    # Fill missing interpretations with weather description if available
    mask = df_copy['weather_interpretation'].isna() & df_copy['weather_description'].notna()
    df_copy.loc[mask, 'weather_interpretation'] = df_copy.loc[mask, 'weather_description']
    
    return df_copy

def create_weather_summary(df):
    """Create a summary of current weather conditions by prefecture"""
    if df.empty:
        print("No data available for weather summary")
        return
        
    print("\n=== Current Weather Summary by Prefecture ===")
    
    try:
        # Get current conditions (earliest time with weather data)
        # Find the earliest time that has weather descriptions
        weather_times = df[df['weather_description'].notna()]['forecast_time'].unique()
        
        if len(weather_times) == 0:
            print("No weather condition data available in dataset")
            return
            
        current_time = min(weather_times)
        print(f"Using forecast time: {current_time}")
        current_weather = df[df['forecast_time'] == current_time].copy()
        
        if current_weather.empty:
            print("No current weather data available")
            return
            
        current_weather = add_weather_interpretations(current_weather)
        
        def safe_mode(x):
            """Safely get mode or fallback to first value"""
            if x.empty:
                return 'N/A'
            try:
                mode_result = x.mode()
                if mode_result.empty:
                    return x.iloc[0] if not x.empty else 'N/A'  # Return first value if no mode
                return mode_result.iloc[0]
            except Exception:
                return x.iloc[0] if not x.empty else 'N/A'

        # Filter to records that have weather information
        weather_data = current_weather[current_weather['weather_interpretation'].notna()].copy()
        
        if weather_data.empty:
            print("No weather condition data available for current time")
            return
        
        # Use weather_interpretation for summary
        weather_field = 'weather_interpretation'
        
        print(f"Showing weather summary for {len(weather_data)} areas with weather data:")
        
        agg_dict = {
            'area_name': 'count',
            weather_field: safe_mode
        }
        
        # Add numeric columns that have actual data
        if 'precipitation_prob' in weather_data.columns:
            precip_data = weather_data['precipitation_prob'].dropna()
            if not precip_data.empty:
                agg_dict['precipitation_prob'] = 'mean'
        
        if 'temperature' in weather_data.columns:
            temp_data = weather_data['temperature'].dropna()
            if not temp_data.empty:
                agg_dict['temperature'] = 'mean'
                
        # Add optional temperature columns if they exist and have data
        if 'temp_min' in weather_data.columns:
            min_temp_data = weather_data['temp_min'].dropna()
            if not min_temp_data.empty:
                agg_dict['temp_min'] = 'mean'
                
        if 'temp_max' in weather_data.columns:
            max_temp_data = weather_data['temp_max'].dropna()
            if not max_temp_data.empty:
                agg_dict['temp_max'] = 'mean'
        
        summary = weather_data.groupby('prefecture').agg(agg_dict).round(1)
        
        # Set column names based on available data
        col_names = ['Areas', 'Common Weather']
        if 'precipitation_prob' in agg_dict:
            col_names.append('Avg Precip %')
        if 'temperature' in agg_dict:
            col_names.append('Avg Temp')
        if 'temp_min' in agg_dict:
            col_names.append('Avg Min Temp')
        if 'temp_max' in agg_dict:
            col_names.append('Avg Max Temp')
            
        summary.columns = col_names
        print(summary)
        
        # Additional data insights
        print(f"\n=== Data Coverage Summary ===")
        print(f"Total forecast records: {len(df)}")
        print(f"Records with weather conditions: {len(df[df['weather_interpretation'].notna()])}")
        print(f"Records with precipitation probability: {len(df[df['precipitation_prob'].notna()])}")
        print(f"Records with temperature data: {len(df[df['temperature'].notna()])}")
        print(f"Prefectures covered: {len(df['prefecture'].unique())}")
        print(f"Cities/Areas covered: {len(df['area_name'].unique())}")
        print(f"Forecast period: {df['forecast_date'].min()} to {df['forecast_date'].max()}")
        
        # Show most common weather conditions
        weather_counts = df['weather_interpretation'].value_counts().head(5)
        if not weather_counts.empty:
            print(f"\n=== Most Common Weather Conditions ===")
            for weather, count in weather_counts.items():
                print(f"  {weather}: {count} forecasts")
        
    except Exception as e:
        print(f"Error creating weather summary: {e}")
        print("Continuing with basic data processing...")
    print(f"Forecast period: {df['forecast_date'].min()} to {df['forecast_date'].max()}")

def single_scrape_cycle(cycle_num=None, continuous_mode=False):
    """Execute a single scraping cycle"""
    cycle_start = datetime.now()
    
    if cycle_num:
        print(f"\n{'='*60}")
        print(f"=== SCRAPING CYCLE #{cycle_num} ===")
        print(f"{'='*60}")
    
    print(f"Starting scrape at: {cycle_start}")
    
    try:
        # Execute the complete scraping process
        weather_data = scrape_multiple_prefectures()

        if not weather_data.empty:
            print(f"\n✓ Successfully collected {len(weather_data)} weather records")
            
            if continuous_mode:
                # In continuous mode, append to single file
                final_data = process_and_append_data(weather_data)
            else:
                # In single mode, create timestamped files
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                basic_filename = f"jma_weather_data_{timestamp}.csv"
                final_data = process_and_save_data(weather_data, basic_filename)
            
            if final_data is not None and not final_data.empty:
                # Add weather interpretations and create summary
                interpreted_data = add_weather_interpretations(final_data)
                create_weather_summary(interpreted_data)
                
                if continuous_mode:
                    # Append interpreted data to continuous file
                    append_interpreted_data(interpreted_data)
                    
                else:
                    # Save to timestamped files (single mode)
                    try:
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                        enhanced_filename = f"jma_weather_interpreted_{timestamp}.csv"
                        interpreted_data.to_csv(enhanced_filename, index=False, encoding='utf-8-sig')
                        print(f"\n✓ Enhanced data saved to: {enhanced_filename}")
                        
                        # Also maintain a "latest" version
                        latest_filename = "jma_weather_latest.csv"
                        interpreted_data.to_csv(latest_filename, index=False, encoding='utf-8-sig')
                        print(f"✓ Latest data updated: {latest_filename}")
                        
                    except Exception as e:
                        print(f"Warning: Could not save enhanced data: {e}")
                
                execution_time = datetime.now() - cycle_start
                print(f"\n=== Scraping Cycle Completed Successfully ===")
                print(f"Finished at: {datetime.now()}")
                print(f"Cycle execution time: {execution_time}")
                return True
            else:
                print("✗ Error processing weather data")
                return False
        else:
            print("✗ No weather data was collected. Please check your internet connection.")
            return False
            
    except Exception as e:
        print(f"\n✗ Error in scraping cycle: {e}")
        return False

def continuous_monitoring_mode():
    """Run continuous monitoring every 30 minutes"""
    print("=== JMA CONTINUOUS WEATHER MONITORING ===")
    print("Scraping weather data every 30 minutes (48 times per day)")
    print("Press Ctrl+C to stop monitoring")
    print(f"Monitoring started at: {datetime.now()}")
    
    cycle_count = 0
    start_time = datetime.now()
    
    try:
        while True:
            cycle_count += 1
            success = single_scrape_cycle(cycle_count, continuous_mode=True)
            
            if success:
                print(f"\n✓ Cycle #{cycle_count} completed successfully")
            else:
                print(f"\n✗ Cycle #{cycle_count} failed")
            
            # Calculate time for next scrape
            next_scrape = datetime.now() + pd.Timedelta(minutes=30)
            print(f"Next scrape scheduled at: {next_scrape}")
            print(f"Total cycles completed: {cycle_count}")
            
            # Sleep for 30 minutes (1800 seconds)
            print("\nWaiting 30 minutes for next scrape...")
            time.sleep(1800)  # 30 minutes = 1800 seconds
            
    except KeyboardInterrupt:
        total_runtime = datetime.now() - start_time
        print(f"\n\n{'='*60}")
        print("=== MONITORING INTERRUPTED BY USER ===")
        print(f"Total runtime: {total_runtime}")
        print(f"Total scraping cycles completed: {cycle_count}")
        print(f"Monitoring ended at: {datetime.now()}")
        print(f"{'='*60}")
    except Exception as e:
        print(f"\n✗ Unexpected error in monitoring: {e}")
    finally:
        print(f"\nSession ended at: {datetime.now()}")

def main():
    """Main execution function with mode selection"""
    import sys
    
    print("=== JMA Weather Data Scraper ===")
    print("Scraping city-wise weather data from Japan Meteorological Agency")
    print()
    
    # Check if continuous mode is requested
    if len(sys.argv) > 1 and sys.argv[1].lower() in ['continuous', 'monitor', 'auto']:
        continuous_monitoring_mode()
    else:
        print("Running single scrape mode...")
        print("To run continuous monitoring (every 30 minutes), use:")
        print("  python jma_weather_scraper.py continuous")
        print()
        
        start_time = datetime.now()
        print(f"Single scrape started at: {start_time}")
        
        try:
            success = single_scrape_cycle()
            if not success:
                print("\n✗ Scraping failed")
        except KeyboardInterrupt:
            print(f"\n✗ Scraping interrupted by user")
        except Exception as e:
            print(f"\n✗ Unexpected error occurred: {e}")
            print("Please check your internet connection and try again.")
        finally:
            print(f"Session ended at: {datetime.now()}")

if __name__ == "__main__":
    main()