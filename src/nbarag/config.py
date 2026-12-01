import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
RAW = ROOT / "data" / "raw"
CURRENT_SEASON = "2026-27"
SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26", CURRENT_SEASON]


def database_url() -> str:
    return os.environ["DATABASE_URL"]
