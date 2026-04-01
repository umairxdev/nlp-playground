"""
Corpus loading and text preprocessing utilities.
"""
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
DEFAULT_CORPUS_PATH = DATA_DIR / "default_corpus.txt"


def tokenize(text: str) -> list[str]:
    """Lowercase and extract word tokens."""
    return re.findall(r"\w+", text.lower())


def load_corpus(path: Path = DEFAULT_CORPUS_PATH) -> str:
    """Load a corpus from a file path."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_corpus_from_string(text: str) -> str:
    """Accept corpus as raw string (for uploads)."""
    return text
