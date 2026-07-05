"""Centralized, non-secret configuration for the cashier agent.

Secrets (API keys) belong in .env / environment variables, loaded via
python-dotenv in agent.py — never here. This module is only for settings
that are safe to commit to version control: the menu, model choices, file
paths, and matching thresholds.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).parent

# --- Menu (edit config/menu.json to change prices/items — no code changes needed) ---
with open(BASE_DIR / "config" / "menu.json", encoding="utf-8") as f:
    _menu_data = json.load(f)

CURRENCY: str = _menu_data["currency"]
MENU: dict[str, int] = _menu_data["items"]

# --- Database ---
DB_PATH: str = str(BASE_DIR / "cafe.db")

# --- Face recognition ---
FACE_MODEL_NAME = "Facenet512"
FACE_DETECTOR_BACKEND = "opencv"
FACE_MATCH_THRESHOLD = 0.30  # cosine distance; lower = stricter matching

# --- Voice pipeline (via LiveKit Inference — no separate provider API keys needed,
# billed through your LiveKit account) ---
LLM_MODEL = "openai/gpt-4.1-mini"
STT_MODEL = "deepgram/nova-3:ar"
TTS_MODEL = "elevenlabs/eleven_multilingual_v2:ODq5zmih8GrVes37Dizd"