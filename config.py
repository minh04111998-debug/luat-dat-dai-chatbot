from __future__ import annotations

import os
from dotenv import dotenv_values

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUOI4_DIR = os.path.dirname(BASE_DIR)
BUOI4_ENV_PATH = os.path.join(BUOI4_DIR, ".env")
BUOI3_ENV_PATH = r"f:\AI Harness Engneering\buoi-3-rag\.env"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "luat_dat_dai_2026")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash")
LLM_FALLBACK_MODEL = os.getenv("GEMINI_LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite")

DEFAULT_TOP_K = 6
MAX_HISTORY_TURNS = 10


def load_gemini_api_key() -> str:
    """Resolve GEMINI_API_KEY from env, Buoi-4/.env, or Buoi-3/.env without importing QDRANT_URL."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key

    for env_path in (BUOI4_ENV_PATH, BUOI3_ENV_PATH):
        if os.path.exists(env_path):
            vals = dotenv_values(env_path)
            candidate = (vals.get("GEMINI_API_KEY") or "").strip()
            if candidate:
                return candidate

    raise RuntimeError(
        "GEMINI_API_KEY not found in environment, Buoi-4/.env, or buoi-3-rag/.env"
    )
