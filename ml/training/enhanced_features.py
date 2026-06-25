"""
Enhanced feature engineering for LightGBM and advanced models.
Adds interaction terms, more granular lags, and additional rolling features.
"""

import logging
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def add_short_term_lags(df: pd.DataFrame, target_col: str = "Real_Used_Volume") -> pd.DataFrame:
    """Add short-term lag features (1h, 2h, 3h, 6h, 12h)."""
    df = df.copy()
    
    if target_col not in df.columns:
        log.warning(f"Target column {target_col} not found. Skipping short-term lags.")
        return df
    
    for lag in [1, 2, 3, 6, 12]:
        df[f'load_lag_{lag}h'] = df[target_col].shift(lag)
    
    log.info(f"Added short-term lags: 1h, 2h, 3h, 6h, 12h")
    return df


def add_short_term_rolling(df: pd.DataFrame, target_col: str = "Real_Used_Volume") -> pd.DataFrame:
    """Add short-term rolling features (3h, 6h, 12h)."""
    df = df.copy()
    
    if target_col not in df.columns:
        log.warning(f"Target column {target_col} not found. Skipping short-term rolling.")
        return df
    
    for window in [3, 6, 12]:
        df[f'load_rolling_mean_{window}h'] = df[target_col].rolling(window).mean()
        df[f'load_rolling_std_{window}h'] = df[target_col].rolling(window).std()
        df[f'load_rolling_min_{window}h'] = df[target_col].rolling(window).min()
        df[f'load_rolling_max_{window}h'] = df[target_col].rolling(window).max()
    
    log.info(f"Added short-term rolling features: 3h, 6h, 12h (mean, std, min, max)")
    return df


def add_rate_of_change(df: pd.DataFrame, target_col: str = "Real_Used_Volume") -> pd.DataFrame:
    """Add rate of change features."""
    df = df.copy()
    
    if target_col not in df.columns:
        log.warning(f"Target column {target_col} not found. Skipping rate of change.")
        return df
    
    df['load_change_1h'] = df[target_col].diff(1)
    df['load_change_24h'] = df[target_col].diff(24)
    df['load_change_rate_1h'] = df[target_col].pct_change(1)
    df['load_change_rate_24h'] = df[target_col].pct_change(24)
    
    # Acceleration (second derivative)
    df['load_acceleration_1h'] = df['load_change_1h'].diff(1)
    
    log.info("Added rate of change features")
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction features between temperature and time/calendar."""
    df = df.copy()
    
    if 'Forecast_Temperature(°C)' in df.columns:
        temp_col = 'Forecast_Temperature(°C)'
    elif 'temperature' in df.columns:
        temp_col = 'temperature'
    else:
        log.warning("Temperature column not found. Skipping interaction features.")
        return df
    
    if 'hour' in df.columns:
        # Temperature x Hour (captures cooling load in hot afternoons)
        df['temp_hour_interaction'] = df[temp_col] * df['hour']
        df['temp_hour_squared'] = df[temp_col] * (df['hour'] ** 2)
    
    if 'Is_Weekend' in df.columns:
        # Temperature x Weekend (different patterns on weekends)
        df['temp_weekend_interaction'] = df[temp_col] * df['Is_Weekend']
    
    if 'Season' in df.columns:
        # Temperature deviation from seasonal average
        seasonal_temp_avg = df.groupby('Season')[temp_col].transform('mean')
        df['temp_deviation_from_season'] = df[temp_col] - seasonal_temp_avg
    
    log.info("Added interaction features")
    return df


def add_degree_days(df: pd.DataFrame) -> pd.DataFrame:
    """Add heating and cooling degree days."""
    df = df.copy()
    
    if 'Forecast_Temperature(°C)' in df.columns:
        temp_col = 'Forecast_Temperature(°C)'
    elif 'temperature' in df.columns:
        temp_col = 'temperature'
    else:
        log.warning("Temperature column not found. Skipping degree days.")
        return df
    
    # Base temperature for comfort (typical: 18°C)
    base_temp = 18.0
    
    df['cooling_degree_days'] = df[temp_col].apply(lambda x: max(0, x - base_temp))
    df['heating_degree_days'] = df[temp_col].apply(lambda x: max(0, base_temp - x))
    
    log.info("Added heating/cooling degree days")
    return df


def add_lag_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add ratios between different lag periods."""
    df = df.copy()
    
    # Ratio between 24h and 168h lags
    if 'load_lag_24h' in df.columns and 'load_lag_168h' in df.columns:
        df['lag_ratio_24h_168h'] = df['load_lag_24h'] / (df['load_lag_168h'] + 1)
    
    # Ratio between 1h and 24h lags
    if 'load_lag_1h' in df.columns and 'load_lag_24h' in df.columns:
        df['lag_ratio_1h_24h'] = df['load_lag_1h'] / (df['load_lag_24h'] + 1)
    
    log.info("Added lag ratio features")
    return df


def add_time_since_events(df: pd.DataFrame) -> pd.DataFrame:
    """Add time since last peak/trough."""
    df = df.copy()
    
    if 'Real_Used_Volume' not in df.columns:
        log.warning("Real_Used_Volume not found. Skipping time since events.")
        return df
    
    # Hours since daily peak
    if 'hour' in df.columns:
        typical_peak_hour = 11  # Based on data analysis
        df['hours_since_peak'] = (df['hour'] - typical_peak_hour) % 24
        df['hours_to_peak'] = (typical_peak_hour - df['hour']) % 24
    
    log.info("Added time since events")
    return df


def build_enhanced_features(
    df: pd.DataFrame,
    include_short_lags: bool = True,
    include_short_rolling: bool = True,
    include_rate_of_change: bool = True,
    include_interactions: bool = True,
    include_degree_days: bool = True,
    include_lag_ratios: bool = True,
    include_time_events: bool = True,
) -> pd.DataFrame:
    """
    Apply all enhanced feature engineering steps.
    
    Args:
        df: Input dataframe with basic features
        include_*: Flags to control which feature sets to add
    
    Returns:
        DataFrame with enhanced features
    """
    log.info("Starting enhanced feature engineering...")
    original_cols = len(df.columns)
    
    if include_short_lags:
        df = add_short_term_lags(df)
    
    if include_short_rolling:
        df = add_short_term_rolling(df)
    
    if include_rate_of_change:
        df = add_rate_of_change(df)
    
    if include_interactions:
        df = add_interaction_features(df)
    
    if include_degree_days:
        df = add_degree_days(df)
    
    if include_lag_ratios:
        df = add_lag_ratios(df)
    
    if include_time_events:
        df = add_time_since_events(df)
    
    new_cols = len(df.columns) - original_cols
    log.info(f"Enhanced feature engineering complete. Added {new_cols} new features.")
    log.info(f"Total features: {len(df.columns)}")
    
    return df


# List of all enhanced features that can be added
ENHANCED_FEATURES = [
    # Short-term lags
    'load_lag_1h', 'load_lag_2h', 'load_lag_3h', 'load_lag_6h', 'load_lag_12h',
    
    # Short-term rolling
    'load_rolling_mean_3h', 'load_rolling_std_3h', 'load_rolling_min_3h', 'load_rolling_max_3h',
    'load_rolling_mean_6h', 'load_rolling_std_6h', 'load_rolling_min_6h', 'load_rolling_max_6h',
    'load_rolling_mean_12h', 'load_rolling_std_12h', 'load_rolling_min_12h', 'load_rolling_max_12h',
    
    # Rate of change
    'load_change_1h', 'load_change_24h', 'load_change_rate_1h', 'load_change_rate_24h',
    'load_acceleration_1h',
    
    # Interactions
    'temp_hour_interaction', 'temp_hour_squared', 'temp_weekend_interaction',
    'temp_deviation_from_season',
    
    # Degree days
    'cooling_degree_days', 'heating_degree_days',
    
    # Lag ratios
    'lag_ratio_24h_168h', 'lag_ratio_1h_24h',
    
    # Time events
    'hours_since_peak', 'hours_to_peak',
]
