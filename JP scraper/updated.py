"""
Dynamic JMA Weather Data Scraper with Automated Scheduling
Scrapes two-week temperature forecast data every 30 minutes
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import json
from datetime import datetime
import schedule
import logging
import os
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('jma_scraper.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Complete list of Japan region codes
REGION_CODES = {
    # Hokkaido
    11: "Soya", 12: "Kamikawa", 13: "Rumoi", 14: "Abashiri",
    15: "Kushiro", 16: "Tokachi", 17: "Ishikari", 18: "Shiribeshi",
    19: "Oshima", 20: "Hiyama", 21: "Iburi", 22: "Hidaka",
    
    # Tohoku
    31: "Aomori", 32: "Iwate", 33: "Miyagi", 34: "Akita",
    35: "Yamagata", 36: "Fukushima",
    
    # Kanto
    40: "Ibaraki", 41: "Tochigi", 42: "Gunma", 43: "Saitama",
    44: "Tokyo", 45: "Chiba", 46: "Kanagawa", 47: "Yamanashi",
    48: "Nagano",
    
    # Hokuriku
    50: "Niigata", 54: "Toyama", 55: "Ishikawa", 56: "Fukui",
    
    # Tokai
    60: "Gifu", 61: "Shizuoka", 62: "Aichi", 63: "Mie",
    
    # Kinki/Kansai
    64: "Shiga", 65: "Kyoto", 66: "Osaka", 67: "Hyogo",
    68: "Nara", 69: "Wakayama",
    
    # Chugoku
    71: "Tottori", 72: "Shimane", 73: "Okayama", 74: "Hiroshima",
    75: "Yamaguchi",
    
    # Shikoku
    80: "Tokushima", 81: "Kagawa", 82: "Ehime", 83: "Kochi",
    
    # Kyushu
    84: "Fukuoka", 85: "Saga", 86: "Nagasaki", 87: "Kumamoto",
    88: "Oita", 89: "Miyazaki", 90: "Kagoshima",
    
    # Okinawa
    91: "Okinawa Main Island", 92: "Daito Island", 93: "Miyako Island",
    94: "Yaeyama"
}


class JMAWeatherScraper:
    """Dynamic weather scraper with scheduling capabilities"""
    
    def __init__(self, output_dir='weather_data', regions=None):
        """
        Initialize the scraper
        
        Args:
            output_dir: Directory to save output files
            regions: Dictionary of region codes to scrape (default: all)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.regions = regions if regions else REGION_CODES
        self.scrape_count = 0
        
        logger.info(f"Initialized scraper with {len(self.regions)} regions")
        logger.info(f"Output directory: {self.output_dir.absolute()}")
    
    def scrape_region(self, region_code, region_name):
        """Scrape weather data for a single region"""
        url = f"https://www.data.jma.go.jp/cpd/twoweek/en/?fuk={region_code}"
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Connection': 'keep-alive',
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            data = {
                'region_code': region_code,
                'region_name': region_name,
                'url': url,
                'scrape_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'title': None,
                'forecast_info': [],
                'temperature_data': [],
                'tables': [],
                'images': []
            }
            
            # Get page title
            title = soup.find('title')
            if title:
                data['title'] = title.text.strip()
            
            # Extract forecast text
            main_content = soup.find('body')
            if main_content:
                paragraphs = main_content.find_all('p')
                for p in paragraphs:
                    text = p.get_text(strip=True)
                    if text and len(text) > 20:
                        data['forecast_info'].append(text)
            
            # Extract tables
            tables = soup.find_all('table')
            for idx, table in enumerate(tables):
                table_data = []
                rows = table.find_all('tr')
                
                for row in rows:
                    cols = row.find_all(['td', 'th'])
                    cols_text = [col.get_text(strip=True) for col in cols]
                    
                    cols_with_attrs = []
                    for col in cols:
                        cell_data = {
                            'text': col.get_text(strip=True),
                            'class': col.get('class', []),
                            'style': col.get('style', ''),
                            'title': col.get('title', '')
                        }
                        cols_with_attrs.append(cell_data)
                    
                    if cols_text and any(cols_text):
                        table_data.append({
                            'simple': cols_text,
                            'detailed': cols_with_attrs
                        })
                
                if table_data:
                    data['tables'].append({
                        'table_index': idx,
                        'row_count': len(table_data),
                        'data': table_data
                    })
            
            # Extract images
            images = soup.find_all('img')
            for img in images:
                src = img.get('src', '')
                if src:
                    if src.startswith('/'):
                        src = f"https://www.data.jma.go.jp{src}"
                    elif not src.startswith('http'):
                        src = f"https://www.data.jma.go.jp/cpd/twoweek/en/{src}"
                    
                    data['images'].append({
                        'src': src,
                        'alt': img.get('alt', ''),
                        'title': img.get('title', '')
                    })
            
            return data
            
        except Exception as e:
            logger.error(f"Error scraping {region_name}: {e}")
            return None
    
    def scrape_all_regions(self, delay=1):
        """Scrape all configured regions"""
        logger.info(f"Starting scrape #{self.scrape_count + 1}")
        all_data = []
        
        for idx, (code, name) in enumerate(self.regions.items(), 1):
            data = self.scrape_region(code, name)
            
            if data:
                all_data.append(data)
                logger.info(f"[{idx}/{len(self.regions)}] ✓ {name}")
            else:
                logger.warning(f"[{idx}/{len(self.regions)}] ✗ {name} - Failed")
            
            if idx < len(self.regions):
                time.sleep(delay)
        
        self.scrape_count += 1
        logger.info(f"Scrape complete: {len(all_data)}/{len(self.regions)} regions successful")
        return all_data
    
    def save_data(self, all_data, timestamp=None):
        """Save scraped data with timestamp"""
        if not all_data:
            logger.warning("No data to save")
            return
        
        if timestamp is None:
            timestamp = datetime.now()
        
        timestamp_str = timestamp.strftime('%Y%m%d_%H%M%S')
        
        # Save timestamped JSON (complete data)
        json_file = self.output_dir / f'weather_{timestamp_str}.json'
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved: {json_file}")
        
        # Save/append to master CSV (summary)
        csv_file = self.output_dir / 'weather_history.csv'
        rows = []
        for item in all_data:
            row = {
                'scrape_timestamp': item.get('scrape_timestamp'),
                'region_code': item.get('region_code'),
                'region_name': item.get('region_name'),
                'title': item.get('title'),
                'num_tables': len(item.get('tables', [])),
                'num_images': len(item.get('images', [])),
                'num_forecast_info': len(item.get('forecast_info', [])),
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Append to existing file or create new
        if csv_file.exists():
            df.to_csv(csv_file, mode='a', header=False, index=False, encoding='utf-8-sig')
        else:
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        logger.info(f"Appended to: {csv_file}")
        
        # Save latest snapshot
        latest_file = self.output_dir / 'weather_latest.json'
        with open(latest_file, 'w', encoding='utf-8') as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Updated: {latest_file}")
    
    def run_scheduled_scrape(self):
        """Run a single scheduled scrape"""
        logger.info("="*60)
        logger.info("SCHEDULED SCRAPE STARTED")
        logger.info("="*60)
        
        start_time = time.time()
        all_data = self.scrape_all_regions(delay=1)
        
        if all_data:
            self.save_data(all_data)
        
        elapsed = time.time() - start_time
        logger.info(f"Scrape completed in {elapsed:.2f} seconds")
        logger.info(f"Next scrape in 30 minutes")
        logger.info("="*60 + "\n")
    
    def start_continuous_scraping(self, interval_minutes=30):
        """
        Start continuous scraping at specified interval
        
        Args:
            interval_minutes: Interval between scrapes in minutes (default: 30)
        """
        logger.info("\n" + "="*60)
        logger.info("DYNAMIC JMA WEATHER SCRAPER")
        logger.info("="*60)
        logger.info(f"Scraping interval: Every {interval_minutes} minutes")
        logger.info(f"Regions to scrape: {len(self.regions)}")
        logger.info(f"Output directory: {self.output_dir.absolute()}")
        logger.info("Press Ctrl+C to stop")
        logger.info("="*60 + "\n")
        
        # Run immediately on start
        self.run_scheduled_scrape()
        
        # Schedule future runs
        schedule.every(interval_minutes).minutes.do(self.run_scheduled_scrape)
        
        # Keep running
        try:
            while True:
                schedule.run_pending()
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\n" + "="*60)
            logger.info("SCRAPER STOPPED BY USER")
            logger.info(f"Total scrapes completed: {self.scrape_count}")
            logger.info("="*60)


def main():
    """Main function with configuration options"""
    print("\n" + "="*60)
    print("JMA DYNAMIC WEATHER SCRAPER")
    print("="*60)
    print("\nConfiguration Options:")
    print("1. Scrape ALL regions every 30 minutes (recommended)")
    print("2. Scrape specific regions every 30 minutes")
    print("3. Custom interval (choose your own time)")
    print("4. One-time scrape (no scheduling)")
    
    choice = input("\nEnter your choice (1-4) [default: 1]: ").strip() or "1"
    
    # Select regions
    if choice == "2":
        print("\nAvailable regions:")
        for code, name in sorted(REGION_CODES.items())[:10]:
            print(f"  {code}: {name}")
        print("  ... (and more)")
        
        codes_input = input("\nEnter region codes separated by commas (e.g., 44,45,46): ")
        codes = [int(c.strip()) for c in codes_input.split(',') if c.strip().isdigit()]
        selected_regions = {code: REGION_CODES[code] for code in codes if code in REGION_CODES}
    else:
        selected_regions = REGION_CODES
    
    # Select interval
    if choice == "3":
        interval_input = input("Enter interval in minutes (e.g., 15, 30, 60): ").strip()
        try:
            interval = int(interval_input)
        except:
            interval = 30
            print(f"Invalid input, using default: {interval} minutes")
    else:
        interval = 30
    
    # Initialize scraper
    scraper = JMAWeatherScraper(output_dir='weather_data', regions=selected_regions)
    
    if choice == "4":
        # One-time scrape
        print("\nPerforming one-time scrape...")
        all_data = scraper.scrape_all_regions(delay=1)
        if all_data:
            scraper.save_data(all_data)
        print("\nScrape complete! Check the 'weather_data' folder for results.")
    else:
        # Continuous scraping
        scraper.start_continuous_scraping(interval_minutes=interval)


if __name__ == "__main__":
    main()