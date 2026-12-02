import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
RAW = ROOT / "data" / "raw"
# Keep model downloads and GPU caches inside the project (drive F:), never in the user profile.
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf"))
os.environ.setdefault("CUDA_CACHE_PATH", str(ROOT / "data" / "cuda_cache"))
CURRENT_SEASON = "2026-27"
SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26", CURRENT_SEASON]


def database_url() -> str:
    return os.environ["DATABASE_URL"]
