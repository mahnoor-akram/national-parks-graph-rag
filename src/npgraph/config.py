"""Paths and tunable settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data/corpus"
GRAPH_DIR = ROOT / "data/graph"
CACHE_DIR = ROOT / ".cache"

GEN_MODEL = "openai/gpt-oss-120b"
AUX_MODEL = "openai/gpt-oss-20b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SEED = 42
DAILY_REQUEST_BUDGET = int(os.getenv("LLM_DAILY_BUDGET", "90"))  # per model; observed limit is 100
TOKENS_PER_MINUTE = 8000

CHUNK_TARGET_WORDS = 320
CHUNK_MAX_WORDS = 400
CHUNK_MIN_WORDS = 60
CHUNK_OVERLAP_WORDS = 40


def load_env():
    """Load .env from the repo root, or its parent folder, without overriding the environment."""
    for folder in (ROOT, ROOT.parent):
        path = folder / ".env"
        if path.exists():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.strip().removeprefix("export ").partition("=")
                if sep and not key.startswith("#"):
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
