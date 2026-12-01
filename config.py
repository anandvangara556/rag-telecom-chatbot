"""Central configuration. Secrets come from .env (NFR-03)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA_DIR = ROOT / "data"
FAQ_CSV = DATA_DIR / "faq.csv"
TICKETS_DB = DATA_DIR / "tickets.db"
GUIDE_PDF = DATA_DIR / "telecom_guide.pdf"

CHROMA_DIR = ROOT / "chroma_store"
LOG_FILE = ROOT / "logs" / "interactions.jsonl"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # FR-09
LLM_MODEL = "qwen/qwen3.8-27b"  # FR-13 (PRD names qwen3.6-27b; not served by Groq, 3.8 is its successor)
LLM_TEMPERATURE = 0                                          # FR-12
LLM_REASONING_EFFORT = "none"                                # FR-13

TOP_K = 3                                                    # FR-07
CHUNK_SIZE = 600                                             # FR-16
CHUNK_OVERLAP = 100

COLLECTION_FAQ = "faq"
COLLECTION_TICKETS = "tickets"
COLLECTION_GUIDES = "guides"
