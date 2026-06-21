"""Shared configuration module for the project."""

from .paths import (
    ProjectPaths,
    paths,
    get_tepco_data_file,
    get_tepco_raw_dir,
    get_jma_raw_dir,
    get_table_name,
)

__all__ = [
    "ProjectPaths",
    "paths",
    "get_tepco_data_file",
    "get_tepco_raw_dir",
    "get_jma_raw_dir",
    "get_table_name",
]
