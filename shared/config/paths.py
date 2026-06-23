"""
Path Configuration Module
Loads paths from environment variables to avoid hardcoding user emails in code.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
project_root = Path(__file__).parent.parent.parent
env_path = project_root / ".env"

if env_path.exists():
    load_dotenv(env_path)
else:
    print(f"⚠️ .env file not found at {env_path}")
    print("Using fallback configuration. Copy .env.example to .env and configure.")


class ProjectPaths:
    """Centralized path configuration for the project."""
    
    # Base paths
    WORKSPACE_BASE = os.getenv(
        "WORKSPACE_BASE_PATH",
        "/Workspace/Users/YOUR_EMAIL/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability"
    )
    DATA_DIR = os.getenv("DATA_DIR", "shared/data")
    
    # Data files
    TEPCO_DATA_FILE = os.getenv("TEPCO_DATA_FILE", "tepco_real_multiyear.csv")
    TEPCO_RAW_DIR = os.getenv("TEPCO_RAW_DIR", "tepco real data")
    JMA_RAW_DIR = os.getenv("JMA_RAW_DIR", "jma_raw")
    
    # Unity Catalog
    CATALOG = os.getenv("CATALOG", "electricity")
    SCHEMA = os.getenv("SCHEMA", "forecasting")
    
    # Computed paths
    @classmethod
    def get_data_path(cls) -> str:
        """Get full path to data directory (works with both Git and Workspace sources)."""
        return str(Path(cls.WORKSPACE_BASE) / cls.DATA_DIR)
    
    @classmethod
    def get_tepco_data_file(cls) -> str:
        """Get full path to TEPCO combined data file."""
        return f"{cls.get_data_path()}/{cls.TEPCO_DATA_FILE}"
    
    @classmethod
    def get_tepco_raw_dir(cls) -> str:
        """Get full path to TEPCO raw data directory."""
        return f"{cls.get_data_path()}/{cls.TEPCO_RAW_DIR}"
    
    @classmethod
    def get_jma_raw_dir(cls) -> str:
        """Get full path to JMA raw data directory."""
        return f"{cls.get_data_path()}/{cls.JMA_RAW_DIR}"
    
    @classmethod
    def get_table_name(cls, table: str) -> str:
        """Get fully qualified table name."""
        return f"{cls.CATALOG}.{cls.SCHEMA}.{table}"


# Convenience instance
paths = ProjectPaths()


# Quick access functions for notebooks
def get_tepco_data_file() -> str:
    """Get path to TEPCO combined data file."""
    return paths.get_tepco_data_file()


def get_tepco_raw_dir() -> str:
    """Get path to TEPCO raw data directory."""
    return paths.get_tepco_raw_dir()


def get_jma_raw_dir() -> str:
    """Get path to JMA raw data directory."""
    return paths.get_jma_raw_dir()


def get_table_name(table: str) -> str:
    """Get fully qualified Unity Catalog table name."""
    return paths.get_table_name(table)


# Print configuration on import (helpful for debugging)
if __name__ == "__main__":
    print("=" * 80)
    print("PROJECT PATH CONFIGURATION")
    print("=" * 80)
    print(f"Workspace Base: {paths.WORKSPACE_BASE}")
    print(f"Data Directory: {paths.get_data_path()}")
    print(f"TEPCO Data File: {paths.get_tepco_data_file()}")
    print(f"TEPCO Raw Dir: {paths.get_tepco_raw_dir()}")
    print(f"JMA Raw Dir: {paths.get_jma_raw_dir()}")
    print(f"Unity Catalog: {paths.CATALOG}.{paths.SCHEMA}")
    print("=" * 80)
