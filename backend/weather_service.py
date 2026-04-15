import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv
import json
from datetime import datetime, timedelta
import logging
from backend.logging_config import configure_logging

logger = logging.getLogger(__name__)

# Gemini SDK is optional; service should still initialize without it.
try:
    import google.generativeai as genai
    GEMINI_SDK_AVAILABLE = True
except Exception as e:
    genai = None
    GEMINI_SDK_AVAILABLE = False
    logger.warning(f"⚠️ Google Generative AI SDK not available: {e}")

# Import LangChain dependencies with graceful fallbacks
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import PromptTemplate
    LANGCHAIN_AVAILABLE = True
except Exception as e:
    LANGCHAIN_AVAILABLE = False
    logger.warning(f"⚠️ LangChain dependencies not available: {e}")

# Import LM Studio service
try:
    from backend.lmstudio_service import LMStudioService
    LM_STUDIO_AVAILABLE = True
except Exception as e:
    LM_STUDIO_AVAILABLE = False
    logger.warning(f"⚠️ LM Studio service not available: {e}")

# Import LangGraph service
try:
    from backend.langgraph_service import LangGraphWeatherService
    LANGGRAPH_AVAILABLE = True
except Exception as e:
    LANGGRAPH_AVAILABLE = False
    logger.warning(f"⚠️ LangGraph service not available: {e}")

# Import Ensemble service
try:
    from backend.ensemble_service import EnsemblePredictionService
    ENSEMBLE_AVAILABLE = True
except Exception as e:
    ENSEMBLE_AVAILABLE = False
    logger.warning(f"⚠️ Ensemble service not available: {e}")

# Configure logging
configure_logging()
logger = logging.getLogger(__name__)

load_dotenv()

class WeatherPredictionService:
    def __init__(self):
        try:
            logger.info("🔄 Initializing Weather Prediction Service with LangChain...")
            
            # Initialize variables
            self.lm_studio_service = None
            self.langgraph_service = None
            self.ensemble_service = None
            self.llm = None
            self.gemini_available = False
            
            # Load CSV data first (this doesn't require API keys)
            self.csv_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'Generated_electricity_load_japan_past365days_much_more_reduced.csv')
            self.data = None
            self.load_data()
            
            # Try to load environment variables
            self.gemini_api_key = os.getenv('GEMINI_API_KEY')
            if self.gemini_api_key:
                if not GEMINI_SDK_AVAILABLE:
                    logger.warning("⚠️ GEMINI_API_KEY is set but Gemini SDK is unavailable - disabling Gemini features")
                    self.gemini_available = False
                else:
                    try:
                        # Configure the Gemini AI
                        genai.configure(api_key=self.gemini_api_key)

                        # Initialize the LangChain Gemini model (if available)
                        if LANGCHAIN_AVAILABLE:
                            self.llm = ChatGoogleGenerativeAI(
                                model="gemini-2.0-flash-exp",
                                google_api_key=self.gemini_api_key,
                                temperature=0.7,
                                max_tokens=2000,
                                convert_system_message_to_human=True
                            )
                            logger.info("✅ Gemini AI with LangChain initialized successfully")
                        else:
                            self.llm = None
                            logger.warning("⚠️ LangChain not available, using basic Gemini API")

                        self.gemini_available = True

                    except Exception as gemini_error:
                        logger.warning(f"⚠️ Gemini AI initialization failed: {gemini_error}")
                        self.gemini_available = False
            else:
                logger.warning("⚠️ GEMINI_API_KEY not found - Gemini AI features disabled")
            
            # Initialize LM Studio service for local LLM (independent of Gemini)
            if LM_STUDIO_AVAILABLE:
                try:
                    self.lm_studio_service = LMStudioService()
                    if self.lm_studio_service.available:
                        logger.info("🏠 LM Studio service initialized and available")
                    else:
                        logger.warning("⚠️ LM Studio service initialized but not available")
                except Exception as e:
                    logger.error(f"⚠️ Could not initialize LM Studio service: {e}")
                    self.lm_studio_service = None
            else:
                logger.warning("⚠️ LM Studio service not available")
                self.lm_studio_service = None
            
            # Initialize LangGraph multi-agent service for advanced orchestration
            if LANGGRAPH_AVAILABLE:
                try:
                    self.langgraph_service = LangGraphWeatherService(
                        weather_service=self,
                        lm_studio_service=self.lm_studio_service
                    )
                    if self.langgraph_service.available:
                        logger.info("🧠 LangGraph multi-agent service initialized successfully")
                    else:
                        logger.warning("⚠️ LangGraph service initialized but not available")
                except Exception as e:
                    logger.error(f"⚠️ Could not initialize LangGraph service: {e}")
                    self.langgraph_service = None
            else:
                logger.warning("⚠️ LangGraph service not available")
                self.langgraph_service = None

            # Initialize Ensemble service (Week 4)
            if ENSEMBLE_AVAILABLE:
                try:
                    self.ensemble_service = EnsemblePredictionService(
                        lm_studio_service=self.lm_studio_service,
                        langgraph_service=self.langgraph_service,
                        weather_service=self,
                    )
                    logger.info("🎯 Ensemble prediction service initialized successfully")
                except Exception as e:
                    logger.error(f"⚠️ Could not initialize Ensemble service: {e}")
                    self.ensemble_service = None
            else:
                logger.warning("⚠️ Ensemble service not available")
                self.ensemble_service = None

            logger.info(f"✅ Weather service initialized successfully with {len(self.data) if self.data is not None else 0} records")
            
        except Exception as e:
            logger.error(f"❌ Error initializing weather service: {str(e)}")
            # Don't raise the exception - allow partial initialization
            # Initialize minimal required attributes
            if not hasattr(self, 'data'):
                self.data = None
            if not hasattr(self, 'lm_studio_service'):
                self.lm_studio_service = None
            if not hasattr(self, 'langgraph_service'):
                self.langgraph_service = None
            if not hasattr(self, 'ensemble_service'):
                self.ensemble_service = None
            if not hasattr(self, 'gemini_available'):
                self.gemini_available = False
            
            logger.info(f"✅ Weather service initialized successfully with {len(self.data) if self.data is not None else 0} records")

    def load_data(self):
        """Load and prepare the CSV data"""
        try:
            if not os.path.exists(self.csv_path):
                raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
                
            self.data = pd.read_csv(self.csv_path)
            self.data['Datetime'] = pd.to_datetime(self.data['Datetime'])
            self.data = self.data.sort_values('Datetime')
            logger.info("📊 CSV data loaded: %d records from %s", len(self.data), self.csv_path)
            
        except Exception as e:
            logger.error("Error loading CSV data: %s", e)
            self.data = None
            raise

    def get_langgraph_status(self):
        """Return LangGraph service status for API endpoints."""
        if self.langgraph_service:
            return {
                'available': self.langgraph_service.available,
                'agent_count': 5,
                'agent_configs': {
                    'data_collector': {'description': 'Gathers weather data', 'confidence_threshold': 0.8},
                    'pattern_analyzer': {'description': 'Analyzes weather patterns', 'confidence_threshold': 0.7},
                    'meteorologist': {'description': 'Applies meteorological science', 'confidence_threshold': 0.9},
                    'confidence_assessor': {'description': 'Evaluates reliability', 'confidence_threshold': 0.6},
                    'prediction_generator': {'description': 'Synthesises structured day-card forecasts', 'confidence_threshold': 0.8},
                }
            }
        return {'available': False, 'agent_count': 0, 'agent_configs': {}}


class LoadForecastService(WeatherPredictionService):
    """Electricity load forecast orchestration service.

    This is currently a thin alias over WeatherPredictionService so existing
    weather-centric pipelines continue to work while /api/forecast/* routes
    adopt load-focused naming. Future iterations can override prompts and
    output shaping here without breaking callers that still use
    WeatherPredictionService.
    """

    # For now we inherit all behavior; customization can be added later.
    pass
    
    def get_recent_weather_data(self, days=7):
        """Get recent weather data for analysis"""
        try:
            if self.data is None:
                logger.error("❌ No weather data available")
                return None
            
            # Get the last N days of data
            end_date = self.data['Datetime'].max()
            start_date = end_date - timedelta(days=days)
            
            recent_data = self.data[self.data['Datetime'] >= start_date].copy()
            
            # Group by day and calculate averages
            recent_data['Date'] = recent_data['Datetime'].dt.date
            daily_avg = recent_data.groupby('Date').agg({
                'Forecast_Temperature(°C)': 'mean',
                'Forecast_Humidity(%)': 'mean',
                'Forecast_Solar(kWh/m²/day)': 'mean',
                'Forecast_WindSpeed(m/s)': 'mean',
                'Forecast_Rainfall(mm)': 'mean',
                'Forecast_CloudCover(0-10)': 'mean',
                'Actual_Temperature(°C)': 'mean',
                'Actual_Humidity(%)': 'mean',
                'Actual_Solar(kWh/m²/day)': 'mean',
                'Actual_WindSpeed(m/s)': 'mean',
                'Actual_Rainfall(mm)': 'mean',
                'Actual_CloudCover(0-10)': 'mean',
                'Weather_Variability_Index': 'mean'
            }).round(2)
            
            logger.info(f"📈 Retrieved {len(daily_avg)} days of recent weather data")
            return daily_avg
            
        except Exception as e:
            logger.error(f"❌ Error getting recent weather data: {str(e)}")
            return None
    
    def get_weather_statistics(self):
        """Get statistical summary of weather data"""
        try:
            if self.data is None:
                return None
            
            weather_cols = [
                'Actual_Temperature(°C)', 'Actual_Humidity(%)', 
                'Actual_Solar(kWh/m²/day)', 'Actual_WindSpeed(m/s)',
                'Actual_Rainfall(mm)', 'Actual_CloudCover(0-10)'
            ]
            
            stats = self.data[weather_cols].describe().round(2)
            logger.info("📊 Weather statistics calculated successfully")
            return stats
            
        except Exception as e:
            logger.error(f"❌ Error calculating weather statistics: {str(e)}")
            return None
    
    def create_weather_prompt(self, location="Tokyo", prediction_days=3):
        """Create a comprehensive prompt for weather prediction"""
        try:
            recent_data = self.get_recent_weather_data(7)
            stats = self.get_weather_statistics()
            
            if recent_data is None or stats is None:
                logger.error("❌ Unable to load weather data for prompt creation")
                return None
            
            # Build weather context
            recent_summary = self._build_weather_context(recent_data)
            stats_summary = self._build_stats_context(stats)
            
            prompt_template = PromptTemplate(
                input_variables=["location", "prediction_days", "recent_summary", "stats_summary"],
                template="""You are an advanced weather prediction AI specializing in Japanese weather patterns. You have access to historical electricity load data from Japan which contains comprehensive weather information.

Location: {location}, Japan
Prediction Period: Next {prediction_days} days
Current Date: November 2025 (Late Autumn)

RECENT WEATHER DATA (Last 7 days):
{recent_summary}

HISTORICAL STATISTICS:
{stats_summary}

Please provide a detailed weather forecast with the following structure:

**WEATHER FORECAST for {location} - Next {prediction_days} days:**

**Day-by-Day Predictions:**
[For each day, provide:]
- Day X: [Date estimate]
- Temperature: High XX°C / Low XX°C
- Humidity: XX%
- Precipitation: XX% chance, XX mm expected
- Wind: XX km/h from [direction]
- Cloud Cover: XX% (Clear/Partly Cloudy/Cloudy/Overcast)
- Conditions: [Brief description]

**WEATHER ANALYSIS:**
- Current Trend: [Describe recent weather patterns]
- Seasonal Context: [November weather expectations for Japan]
- Confidence Level: [High/Medium/Low] and reasoning

**ACTIONABLE INSIGHTS:**
- Best times for outdoor activities
- Clothing recommendations
- Energy consumption expectations
- Any weather warnings or advisories

**DATA SOURCE:** Japan Electricity Load Historical Weather Data

Please provide realistic, detailed predictions based on typical Japanese seasonal patterns and the historical data trends."""
            )
            
            logger.info("🔮 Weather prompt created successfully")
            return prompt_template, {
                "location": location,
                "prediction_days": prediction_days,
                "recent_summary": recent_summary,
                "stats_summary": stats_summary
            }
            
        except Exception as e:
            logger.error(f"❌ Error creating weather prompt: {str(e)}")
            return None
    
    def _build_weather_context(self, recent_data):
        """Build readable context from recent weather data"""
        try:
            if recent_data.empty:
                return "No recent weather data available"
            
            # Get latest values
            latest = recent_data.iloc[-1]
            context = f"""
Temperature: {latest['Actual_Temperature(°C)']:.1f}°C
Humidity: {latest['Actual_Humidity(%)']:.1f}%
Wind Speed: {latest['Actual_WindSpeed(m/s)']:.1f} m/s
Rainfall: {latest['Actual_Rainfall(mm)']:.1f} mm
Cloud Cover: {latest['Actual_CloudCover(0-10)']:.1f}/10
Solar Radiation: {latest['Actual_Solar(kWh/m²/day)']:.1f} kWh/m²/day
Weather Variability: {latest['Weather_Variability_Index']:.2f}

Recent 7-day averages:
- Temperature: {recent_data['Actual_Temperature(°C)'].mean():.1f}°C
- Humidity: {recent_data['Actual_Humidity(%)'].mean():.1f}%
- Wind: {recent_data['Actual_WindSpeed(m/s)'].mean():.1f} m/s
"""
            return context.strip()
            
        except Exception as e:
            logger.error(f"❌ Error building weather context: {str(e)}")
            return f"Weather context error: {str(e)}"
    
    def _build_stats_context(self, stats):
        """Build readable context from weather statistics"""
        try:
            temp_stats = stats['Actual_Temperature(°C)']
            humidity_stats = stats['Actual_Humidity(%)']
            
            context = f"""
Temperature Range: {temp_stats['min']:.1f}°C to {temp_stats['max']:.1f}°C (avg: {temp_stats['mean']:.1f}°C)
Humidity Range: {humidity_stats['min']:.1f}% to {humidity_stats['max']:.1f}% (avg: {humidity_stats['mean']:.1f}%)
Data Quality: Based on {len(self.data)} historical records from Japanese power grid data
"""
            return context.strip()
            
        except Exception as e:
            logger.error(f"❌ Error building stats context: {str(e)}")
            return f"Statistics context error: {str(e)}"
    
    def predict_weather(self, location="Tokyo", prediction_days=3):
        """Generate weather prediction using LangChain and Gemini AI"""
        try:
            logger.info(f"🔮 Starting weather prediction for {location}, {prediction_days} days...")
            
            # Create the weather prompt
            prompt_result = self.create_weather_prompt(location, prediction_days)
            if prompt_result is None:
                logger.warning("⚠️ Failed to create weather prompt - using statistical fallback")
                return self.generate_statistical_prediction(location, prediction_days)
            
            prompt_template, prompt_vars = prompt_result
            
            # Format the prompt with variables
            try:
                formatted_prompt = prompt_template.format(**prompt_vars)
                logger.info("✅ Prompt formatted successfully")
            except Exception as e:
                logger.error(f"❌ Error formatting prompt: {str(e)}")
                return {
                    "error": f"Prompt formatting failed: {str(e)}",
                    "success": False
                }
            
            # Generate prediction using LangChain with proper 2024 syntax
            try:
                if not self.llm:
                    logger.warning("⚠️ Gemini LLM not available - using statistical fallback")
                    return self.generate_statistical_prediction(location, prediction_days, prompt_vars)

                logger.info("🤖 Calling Gemini AI through LangChain...")
                
                # Call the LLM directly with the formatted prompt string
                response = self.llm.invoke(formatted_prompt)
                
                # Extract the prediction text
                if hasattr(response, 'content'):
                    prediction_text = response.content
                else:
                    prediction_text = str(response)
                
                logger.info("✅ AI prediction generated successfully")
                
                return {
                    "prediction": prediction_text,
                    "location": location,
                    "prediction_days": prediction_days,
                    "generated_at": datetime.now().isoformat(),
                    "data_source": "Japan Electricity Load Data (Past 365 days)",
                    "model_used": "LangChain + Gemini Pro",
                    "success": True
                }
                
            except Exception as e:
                logger.error(f"❌ LangChain/Gemini API error: {str(e)}")
                
                # Check if it's a quota/rate limit error
                if "quota" in str(e).lower() or "429" in str(e) or "rate" in str(e).lower():
                    logger.info("🔄 Quota exceeded - using statistical fallback prediction...")
                    return self.generate_statistical_prediction(location, prediction_days, prompt_vars)
                else:
                    logger.warning("⚠️ AI prediction failed - using statistical fallback")
                    return self.generate_statistical_prediction(location, prediction_days, prompt_vars)
            
        except Exception as e:
            logger.error(f"❌ Overall prediction error: {str(e)}")
            return {
                "error": f"Weather prediction service error: {str(e)}",
                "success": False
            }
    
    def get_data_summary(self):
        """Get summary of the loaded data"""
        try:
            if self.data is None:
                logger.error("❌ No data available for summary")
                return None
            
            summary = {
                "total_records": len(self.data),
                "date_range": {
                    "start": self.data['Datetime'].min().isoformat(),
                    "end": self.data['Datetime'].max().isoformat()
                },
                "locations": self.data['Plant_Area'].unique().tolist(),
                "weather_parameters": [
                    "Temperature", "Humidity", "Solar Radiation", 
                    "Wind Speed", "Rainfall", "Cloud Cover"
                ],
                "data_quality": {
                    "missing_values": int(self.data.isnull().sum().sum()),
                    "completeness": f"{((1 - self.data.isnull().sum().sum() / self.data.size) * 100):.1f}%"
                }
            }
            
            logger.info("📊 Data summary generated successfully")
            return summary
        
        except Exception as e:
            logger.error(f"❌ Error generating data summary: {str(e)}")
            return {"error": str(e)}
    
    def generate_statistical_prediction(self, location="Tokyo", prediction_days=3, prompt_vars=None):
        """Generate weather prediction using statistical analysis when AI is unavailable"""
        try:
            logger.info(f"📊 Generating statistical prediction for {location}, {prediction_days} days")
            
            # Get recent weather data and statistics
            recent_data = self.get_recent_weather_data(days=7)
            stats = self.get_weather_statistics()
            
            if recent_data is None or len(recent_data) == 0:
                return {
                    "error": "No weather data available for statistical analysis",
                    "success": False
                }
            
            # Create statistical forecast
            analysis_text, forecast_days = self.create_statistical_forecast(location, prediction_days, recent_data, stats)

            logger.info("✅ Statistical prediction generated successfully")

            return {
                "prediction": analysis_text,
                "forecast_days": forecast_days,
                "forecast_analysis": analysis_text,
                "location": location,
                "prediction_days": prediction_days,
                "generated_at": datetime.now().isoformat(),
                "data_source": "Statistical Analysis of Japan Electricity Load Data",
                "model_used": "Statistical Pattern Analysis (AI Fallback)",
                "success": True,
                "fallback_used": True,
                "note": "AI service temporarily unavailable - using statistical analysis"
            }
            
        except Exception as e:
            logger.error(f"❌ Statistical prediction failed: {str(e)}")
            return {
                "error": f"Statistical prediction failed: {str(e)}",
                "success": False,
                "fallback_available": False
            }
    
    def create_statistical_forecast(self, location, prediction_days, recent_data, stats):
        """Create a weather forecast based on statistical analysis.

        Returns:
            tuple: (prediction_text: str, forecast_days: list[dict])
        """
        logger.debug("Creating statistical forecast: location=%s days=%d", location, prediction_days)
        try:
            # Analyze recent trends
            if len(recent_data) > 1:
                temp_trend = recent_data['Actual_Temperature(°C)'].iloc[-1] - recent_data['Actual_Temperature(°C)'].iloc[0]
                humidity_trend = recent_data['Actual_Humidity(%)'].iloc[-1] - recent_data['Actual_Humidity(%)'].iloc[0]
                wind_trend = recent_data['Actual_WindSpeed(m/s)'].iloc[-1] - recent_data['Actual_WindSpeed(m/s)'].iloc[0]
            else:
                temp_trend = humidity_trend = wind_trend = 0

            # Get current season
            current_month = datetime.now().month
            if current_month in [12, 1, 2]:
                season = "Winter"
                season_context = "Cold, lower humidity, possible snow"
            elif current_month in [3, 4, 5]:
                season = "Spring"
                season_context = "Mild, variable conditions"
            elif current_month in [6, 7, 8]:
                season = "Summer"
                season_context = "Warm, higher humidity"
            else:
                season = "Autumn"
                season_context = "Cooling, moderate humidity"

            # Latest readings
            latest_temp = recent_data['Actual_Temperature(°C)'].iloc[-1]
            latest_humidity = recent_data['Actual_Humidity(%)'].iloc[-1]
            latest_wind = recent_data['Actual_WindSpeed(m/s)'].iloc[-1]

            forecast_days = []
            today = datetime.now().date()

            for day in range(1, prediction_days + 1):
                temp_change = temp_trend * (day / len(recent_data)) + (-2 + 4 * (day % 2))
                projected_temp = round(latest_temp + temp_change, 1)

                humidity_change = humidity_trend * (day / len(recent_data)) + (-5 + 10 * ((day + 1) % 2))
                projected_humidity = round(max(30, min(95, latest_humidity + humidity_change)), 1)

                wind_change = wind_trend * (day / len(recent_data)) + (-1 + 2 * (day % 2))
                projected_wind = round(max(0, latest_wind + wind_change), 1)

                if projected_humidity > 85:
                    precip_chance = 70
                elif projected_humidity > 70:
                    precip_chance = 40 if season in ("Spring", "Autumn") else 55
                else:
                    precip_chance = 15

                from datetime import timedelta as _td
                forecast_date = today + _td(days=day)

                forecast_days.append({
                    "day": day,
                    "date": forecast_date.isoformat(),
                    "temperature_c": projected_temp,
                    "humidity_percent": projected_humidity,
                    "wind_speed_kmh": round(projected_wind * 3.6, 1),
                    "precipitation_chance": precip_chance,
                    "conditions": season_context,
                    "confidence": "Medium",
                })

            analysis = (
                f"Statistical forecast for {location} based on recent weather trends "
                f"and {season.lower()} seasonal patterns. "
                f"Historical average: {stats['Actual_Temperature(°C)']['mean']:.1f}°C, "
                f"range {stats['Actual_Temperature(°C)']['min']:.1f}°C–{stats['Actual_Temperature(°C)']['max']:.1f}°C."
            )

            return analysis, forecast_days

        except Exception as e:
            logger.error(f"❌ Error creating statistical forecast: {str(e)}")
            return f"Statistical analysis unavailable: {str(e)}", []

    # ===================== RAG-ENHANCED METHODS =====================
    
    def _get_season(self, month):
        """Get season based on month (Japanese seasons)"""
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        elif month in [9, 10, 11]:
            return "Autumn"
        else:
            return "Unknown"
    
    # ===== LOCAL LLM PREDICTION METHODS =====
    
    def predict_weather_with_local_llm(self, location="Tokyo", prediction_days=3):
        """Generate weather prediction using local LM Studio LLM"""
        try:
            logger.info(f"🏠 Starting local LLM prediction for {location}, {prediction_days} days...")
            
            if not self.lm_studio_service or not self.lm_studio_service.available:
                logger.warning("⚠️ LM Studio not available - using statistical fallback")
                result = self.generate_statistical_prediction(location, prediction_days)
                if result and result.get('success'):
                    result['fallback_used'] = False  # Not a quota issue
                    result['model_used'] = "Statistical Analysis (LM Studio Not Available)"
                    result['note'] = "LM Studio not available - ensure LM Studio is running and model is loaded"
                return result
            
            # Create optimized prompt for local LLM
            prompt_result = self.create_local_llm_prompt(location, prediction_days)
            if not prompt_result:
                logger.error("❌ Failed to create local LLM prompt")
                # Use statistical prediction but mark it as local fallback
                result = self.generate_statistical_prediction(location, prediction_days)
                if result and result.get('success'):
                    result['fallback_used'] = False  # Not a quota issue
                    result['model_used'] = "Statistical Analysis (Local LLM Setup Issue)"
                    result['note'] = "Local LLM setup issue - using statistical analysis"
                return result
            
            # Generate prediction using LM Studio
            prediction = self.lm_studio_service.generate_weather_prediction(prompt_result)
            
            if prediction:
                logger.info("✅ Local LLM prediction generated successfully")
                return {
                    "prediction": prediction,
                    "location": location,
                    "prediction_days": prediction_days,
                    "generated_at": datetime.now().isoformat(),
                    "model_used": f"Local LLM ({self.lm_studio_service.model_info.get('id', 'LM Studio')})",
                    "method": "local_llm",
                    "source": "local",
                    "enhancement": "Local AI processing - unlimited usage",
                    "success": True
                }
            else:
                logger.warning("⚠️ Local LLM prediction failed - using statistical fallback")
                result = self.generate_statistical_prediction(location, prediction_days)
                if result and result.get('success'):
                    result['fallback_used'] = False  # Not a quota issue
                    result['model_used'] = "Statistical Analysis (Local LLM Failed)"
                    result['note'] = "Local LLM prediction failed - using statistical analysis"
                return result
                
        except Exception as e:
            logger.error(f"❌ Local LLM prediction error: {str(e)}")
            result = self.generate_statistical_prediction(location, prediction_days)
            if result and result.get('success'):
                result['fallback_used'] = False  # Not a quota issue
                result['model_used'] = "Statistical Analysis (Local LLM Error)"
                result['note'] = f"Local LLM error: {str(e)} - using statistical analysis"
            return result
    
    def predict_weather_hybrid(self, location="Tokyo", prediction_days=3, prefer_local=True):
        """Hybrid prediction with multiple fallback options"""
        try:
            logger.info(f"🔄 Starting hybrid prediction for {location} (prefer_local={prefer_local})")

            # Option 1: Local LLM
            if prefer_local and self.lm_studio_service and self.lm_studio_service.available:
                logger.info("🏠 Using Local LLM only")
                return self.predict_weather_with_local_llm(location, prediction_days)

            # Option 2: Standard Gemini
            if hasattr(self, 'llm') and self.llm:
                logger.info("🤖 Using standard Gemini")
                try:
                    gemini_result = self.predict_weather(location, prediction_days)
                    if gemini_result and gemini_result.get('success'):
                        return gemini_result
                    logger.warning("⚠️ Standard Gemini returned non-success payload, continuing fallback chain")
                except Exception as e:
                    if "quota" in str(e).lower() or "429" in str(e):
                        logger.warning("⚠️ Gemini quota exceeded")
                    else:
                        logger.warning(f"⚠️ Standard Gemini failed: {e}")
            
            # Option 3: Groq Cloud (when Gemini expired but Groq key is configured)
            groq_svc = getattr(self.lm_studio_service, 'groq_fallback', None) if self.lm_studio_service else None
            if groq_svc and groq_svc.is_available():
                logger.info("☁️ Using Groq Cloud as Gemini fallback")
                try:
                    prompt = self.create_local_llm_prompt(location, prediction_days)
                    if prompt:
                        groq_prediction = groq_svc.generate_text(prompt, max_tokens=2000, temperature=0.7)
                        if groq_prediction and len(groq_prediction) > 50:
                            return {
                                "prediction": groq_prediction,
                                "location": location,
                                "prediction_days": prediction_days,
                                "generated_at": datetime.now().isoformat(),
                                "model_used": f"Groq Cloud ({groq_svc.model})",
                                "method": "groq_cloud",
                                "success": True,
                                "enhancement": "Groq Cloud fallback - Gemini unavailable",
                            }
                except Exception as groq_err:
                    logger.warning(f"⚠️ Groq Cloud fallback failed: {groq_err}")

            # Option 4: Statistical fallback (always works)
            logger.info("📊 Using statistical analysis fallback")
            result = self.generate_statistical_prediction(location, prediction_days)
            if result:
                result['method'] = 'hybrid_fallback'
                result['enhancement'] = 'Statistical analysis - all AI services unavailable'
            return result
            
        except Exception as e:
            logger.error(f"❌ Hybrid prediction failed: {str(e)}")
            return self.generate_statistical_prediction(location, prediction_days)
    
    def create_local_llm_prompt(self, location, prediction_days):
        """Create optimized prompt for local LLM"""
        try:
            # Get recent data and statistics (smaller context for local LLM)
            recent_data = self.get_recent_weather_data(days=2)  # Less data for efficiency
            stats_df = self.get_weather_statistics()
            
            if recent_data is None or stats_df is None:
                return None
            
            # Extract statistics from DataFrame
            temp_col = 'Actual_Temperature(°C)'
            humidity_col = 'Actual_Humidity(%)'
            wind_col = 'Actual_WindSpeed(m/s)'
            
            avg_temp = stats_df.loc['mean', temp_col] if temp_col in stats_df.columns else 15.0
            min_temp = stats_df.loc['min', temp_col] if temp_col in stats_df.columns else 5.0
            max_temp = stats_df.loc['max', temp_col] if temp_col in stats_df.columns else 30.0
            avg_humidity = stats_df.loc['mean', humidity_col] if humidity_col in stats_df.columns else 60.0
            
            # Get current season
            current_month = datetime.now().month
            current_season = self._get_season(current_month)
            
            # Create concise prompt optimized for local models
            prompt = f"""**WEATHER FORECAST REQUEST**

Location: {location}
Forecast Period: {prediction_days} days
Current Date: {datetime.now().strftime('%Y-%m-%d')}

**CURRENT CONDITIONS:**"""
            
            if not recent_data.empty:
                latest = recent_data.iloc[-1]
                prompt += f"""
Temperature: {latest['Actual_Temperature(°C)']:.1f}°C
Humidity: {latest['Actual_Humidity(%)']:.1f}%
Wind Speed: {latest['Actual_WindSpeed(m/s)']:.1f} m/s
Rainfall: {latest['Actual_Rainfall(mm)']:.1f} mm
Cloud Cover: {latest['Actual_CloudCover(0-10)']:.1f}/10
"""
            
            # Add statistical context (condensed)
            prompt += f"""
**STATISTICAL CONTEXT:**
Average Temperature: {avg_temp:.1f}°C
Temperature Range: {min_temp:.1f}°C to {max_temp:.1f}°C
Average Humidity: {avg_humidity:.1f}%
Season: {current_season}

**TASK:**
Provide a detailed {prediction_days}-day weather forecast for {location}, including:

1. **Daily Breakdown:** High/low temperatures, conditions, precipitation chance
2. **Weather Patterns:** Expected conditions (sunny, cloudy, rainy, etc.)
3. **Wind & Humidity:** Daily predictions with specific values
4. **Confidence Levels:** How certain you are about each prediction
5. **Notable Changes:** Any significant weather pattern shifts

Format as a clear, structured forecast with daily sections."""

            return prompt
            
        except Exception as e:
            logger.error(f"❌ Error creating local LLM prompt: {str(e)}")
            return None
    
    def predict_weather_with_langgraph(self, location="Tokyo", prediction_days=3, workflow_id=None):
        """Advanced weather prediction using LangGraph multi-agent system"""
        try:
            logger.info(f"🧠 Starting LangGraph multi-agent prediction for {location}, {prediction_days} days...")
            
            if not self.langgraph_service or not self.langgraph_service.available:
                logger.warning("⚠️ LangGraph multi-agent service not available - falling back to active methods")
                if self.lm_studio_service and self.lm_studio_service.available:
                    return self.predict_weather_with_local_llm(location, prediction_days)
                # Try Groq Cloud before falling to statistical
                groq_svc = getattr(self.lm_studio_service, 'groq_fallback', None) if self.lm_studio_service else None
                if groq_svc and groq_svc.is_available():
                    try:
                        prompt = self.create_local_llm_prompt(location, prediction_days)
                        if prompt:
                            groq_pred = groq_svc.generate_text(prompt, max_tokens=2000, temperature=0.7)
                            if groq_pred and len(groq_pred) > 50:
                                return {
                                    "prediction": groq_pred, "location": location,
                                    "prediction_days": prediction_days, "success": True,
                                    "generated_at": datetime.now().isoformat(),
                                    "model_used": f"Groq Cloud ({groq_svc.model})",
                                    "method": "groq_cloud", "fallback_used": True,
                                    "note": "LangGraph unavailable - using Groq Cloud",
                                }
                    except Exception:
                        pass
                result = self.generate_statistical_prediction(location, prediction_days)
                if result and result.get('success'):
                    result['fallback_used'] = True
                    result['method'] = "statistical_fallback"
                    result['model_used'] = "Statistical Analysis (LangGraph Unavailable)"
                    result['note'] = "LangGraph multi-agent service unavailable - using statistical analysis"
                return result
            
            # Use LangGraph multi-agent system for the most advanced prediction
            result = self.langgraph_service.predict_weather_with_langgraph(
                location,
                prediction_days,
                workflow_id=workflow_id,
            )
            
            if result and result.get('success'):
                logger.info("✅ LangGraph multi-agent prediction completed successfully")
                # Add additional metadata for LangGraph predictions
                result['timeframe'] = prediction_days  # Ensure consistent naming
                result['advanced_features'] = [
                    "Multi-Agent Architecture",
                    "Intelligent Routing",
                    "Quality Validation", 
                    "Dynamic Fallbacks",
                    "Confidence Assessment",
                    "Specialized Weather Agents"
                ]
                return result
            else:
                logger.warning("⚠️ LangGraph multi-agent prediction failed - using fallback")
                return self.predict_weather_hybrid(location, prediction_days, prefer_local=True)
                
        except Exception as e:
            logger.error(f"❌ LangGraph multi-agent prediction error: {str(e)}")
            # Intelligent fallback chain: LM Studio → Groq → Statistical
            try:
                if self.lm_studio_service and self.lm_studio_service.available:
                    return self.predict_weather_with_local_llm(location, prediction_days)
                # Try Groq Cloud before falling through to statistical
                groq_svc = getattr(self.lm_studio_service, 'groq_fallback', None) if self.lm_studio_service else None
                if groq_svc and groq_svc.is_available():
                    prompt = self.create_local_llm_prompt(location, prediction_days)
                    if prompt:
                        groq_pred = groq_svc.generate_text(prompt, max_tokens=2000, temperature=0.7)
                        if groq_pred and len(groq_pred) > 50:
                            return {
                                "prediction": groq_pred, "location": location,
                                "prediction_days": prediction_days, "success": True,
                                "generated_at": datetime.now().isoformat(),
                                "model_used": f"Groq Cloud ({groq_svc.model})",
                                "method": "groq_cloud", "fallback_used": True,
                                "note": f"LangGraph error: {str(e)} - using Groq Cloud",
                            }
                result = self.generate_statistical_prediction(location, prediction_days)
                if result and result.get('success'):
                    result['fallback_used'] = True
                    result['model_used'] = "Statistical Analysis (LangGraph Error)"
                    result['note'] = f"LangGraph multi-agent error: {str(e)} - using statistical analysis"
                    return result
            except Exception as fallback_error:
                logger.error(f"❌ All prediction methods failed: {str(fallback_error)}")
                return {
                    "error": "All prediction methods failed",
                    "success": False,
                    "details": f"LangGraph error: {str(e)}, Fallback error: {str(fallback_error)}"
                }
    
    def get_lm_studio_status(self):
        """Get detailed status of LM Studio service"""
        try:
            if not self.lm_studio_service:
                return {"status": "❌ Not initialized", "available": False}
            
            return self.lm_studio_service.test_connection()
            
        except Exception as e:
            return {"status": f"❌ Error: {str(e)}", "available": False}
    
    # ------------------------------------------------------------------
    # Week 4: Ensemble prediction
    # ------------------------------------------------------------------

    def predict_weather_ensemble(
        self, location: str = "Tokyo", prediction_days: int = 3,
        season: str = "auto", enable_multiquery: bool = True
    ):
        """Confidence-weighted ensemble prediction combining all available methods."""
        try:
            logger.info(f"🎯 Starting ensemble prediction for {location}, {prediction_days} days")

            if not self.ensemble_service:
                # Lazy initialise if missed during __init__
                if ENSEMBLE_AVAILABLE:
                    self.ensemble_service = EnsemblePredictionService(
                        lm_studio_service=self.lm_studio_service,
                        langgraph_service=self.langgraph_service,
                        weather_service=self,
                    )
                else:
                    # Hard fallback: delegate to LangGraph
                    logger.warning("Ensemble service unavailable – falling back to LangGraph")
                    return self.predict_weather_with_langgraph(location, prediction_days)

            result = self.ensemble_service.predict_ensemble(
                location=location,
                prediction_days=prediction_days,
                season=season,
                enable_multiquery=enable_multiquery,
            )

            if result and result.get("success"):
                logger.info("✅ Ensemble prediction completed successfully")
                result["timeframe"] = prediction_days
                result["advanced_features"] = [
                    "Multi-Method Ensemble",
                    "Confidence-Weighted Aggregation",
                    "Qwen3 CoT Meta-Synthesis",
                    "Dynamic Method Selection",
                    "Quality Filtering",
                ]
                return result
            else:
                logger.warning("Ensemble prediction returned failure – falling back to LangGraph")
                return self.predict_weather_with_langgraph(location, prediction_days)

        except Exception as e:
            logger.error(f"❌ Ensemble prediction error: {e}")
            try:
                return self.predict_weather_with_langgraph(location, prediction_days)
            except Exception:
                return self.generate_statistical_prediction(location, prediction_days)

    def get_ensemble_status(self):
        """Get status of the ensemble prediction service."""
        try:
            if not self.ensemble_service:
                return {"status": "Not initialized", "available": False}
            return self.ensemble_service.get_status()
        except Exception as e:
            return {"status": f"Error: {str(e)}", "available": False}

