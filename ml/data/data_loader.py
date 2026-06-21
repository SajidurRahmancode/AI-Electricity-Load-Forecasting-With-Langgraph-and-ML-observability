import logging
from pathlib import Path
from typing import Optional
import pandas as pd

log = logging.getLogger(__name__)

def load_training_dataframe(csv_path: str, real_data_path: Optional[str] = None) -> tuple[pd.DataFrame, dict]:
    path = Path(real_data_path) if real_data_path and Path(real_data_path).exists() else Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No usable training data found at {path}")
    
    df = pd.read_csv(path)
    source_type = "real" if real_data_path and str(path) == real_data_path else "default_csv"
    
    log.info(f"Loaded {len(df)} rows from {path} (source={source_type})")
    
    return df, {
        "source_type": source_type,
        "source_path": str(path),
        "row_count": len(df),
        "column_count": len(df.columns)
    }
