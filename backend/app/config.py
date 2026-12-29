"""All settings in one place. Change them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("DATA_DIR", ROOT / "storage"))        # created at run time
KNOWLEDGE = Path(os.getenv("KNOWLEDGE_DIR", ROOT / "dataset" / "knowledge"))
WEB = ROOT / "frontend"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "my-assistant")         # your fine-tuned model
EMBED_MODEL = os.getenv("EMBED_MODEL", "paraphrase-multilingual")

MIN_SCORE = float(os.getenv("MIN_SCORE", "0.35"))            # below this = not relevant
TOP_K = 3
MAX_MESSAGE = 4000
MAX_UPLOAD = 10 * 1024 * 1024
MAX_DOCS_PER_USER = 20
RATE_PER_MINUTE = int(os.getenv("RATE_PER_MINUTE", "20"))
WATCH_SECONDS = int(os.getenv("WATCH_SECONDS", "30"))
# Websites allowed to call this backend, separated by commas.
ORIGINS = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "https://ask-anything-ai-chat.netlify.app").split(",") if o.strip()]
