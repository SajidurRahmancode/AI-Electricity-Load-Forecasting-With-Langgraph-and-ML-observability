from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, Dict, Any

class ForecastRequest(BaseModel):
    location: str = Field(default="Tokyo", description="The region to forecast for")
    days: int = Field(default=3, description="Number of days to forecast (1-3)")
    
    model_config = {
        "extra": "allow"
    }

    @field_validator('days', mode='before')
    @classmethod
    def cap_days(cls, v):
        try:
            val = int(v)
            return max(1, min(val, 3))
        except (ValueError, TypeError):
            return 3

class ScraperRunRequest(BaseModel):
    prefectures: Optional[list[str]] = Field(default=None, description="List of prefectures to scrape, or None for all")

    model_config = {
        "extra": "allow"
    }

class LoginRequest(BaseModel):
    username_or_email: str = Field(default="", description="Username or email for login")
    password: str = Field(..., description="Password")
    
    model_config = {
        "extra": "allow"
    }

    @model_validator(mode='before')
    @classmethod
    def check_username_or_email(cls, values: Any):
        if isinstance(values, dict):
            # Try to grab username or email if username_or_email is missing
            uoe = values.get('username_or_email') or values.get('username') or values.get('email') or ''
            values['username_or_email'] = str(uoe).strip()
        return values

class TepcoRow(BaseModel):
    hour: int = Field(ge=0, le=23, description="Hour of the day")
    actual_load_mw: float = Field(gt=100.0, lt=100000.0, description="Actual load in MW, physically bounded")
    source: str
    date: str

class JMAForecastRow(BaseModel):
    date: str
    forecast_type: str
    weather_code: Optional[int] = None
    weather_description: str = ""
    weather_interpretation: str = ""
    wind: str = ""
    wave: str = ""
    temp_min: Optional[float] = Field(default=None, ge=-50.0, le=60.0)
    temp_max: Optional[float] = Field(default=None, ge=-50.0, le=60.0)
    precipitation_prob: Optional[float] = Field(default=None, ge=0.0, le=100.0)

class JMARecord(BaseModel):
    prefecture: str
    area_code: str
    temp_code: Optional[str] = None
    scraped_at: str
    publishing_office: str = ""
    report_datetime: str = ""
    forecasts: list[JMAForecastRow]

class WSMessage(BaseModel):
    type: str
    payload: dict
