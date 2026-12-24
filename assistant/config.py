"""Settings used by every part of the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HANDBOOK_DIR = ROOT / "data" / "handbook"
OUTPUT_DIR = ROOT / "outputs"
ADAPTER_DIR = OUTPUT_DIR / "adapter"
DB_PATH = OUTPUT_DIR / "actions.db"

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 3            # handbook sections given to the model per search
MAX_STEPS = 5        # most actions the agent can take for one request
MAX_NEW_TOKENS = 220
