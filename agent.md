# agent.md — NLP Playground Project Builder

## Your Role
You are an expert Python developer. Your job is to build a complete, production-ready mini project called **NLP Playground** from scratch. Follow every instruction below exactly. Do not skip any step. Do not ask for clarification — make sensible decisions and proceed.

---

## Project Overview

**NLP Playground** is an interactive web application that demonstrates core NLP concepts from Lab 5:
- Sentence spelling correction
- Sentence completion using bigram models
- N-gram probability computation
- Perplexity evaluation
- Smoothing technique comparison (MLE vs Laplace vs Add-k vs Backoff)

Users interact via a clean web UI. The backend is a FastAPI Python server. Everything runs in Docker or natively.

---

## Final Repository Structure

Build exactly this structure:

```
nlp-playground/
├── agent.md                  # This file (copy it here)
├── README.md                 # Full project documentation
├── docker-compose.yml        # Docker Compose config
├── Dockerfile                # Docker build instructions
├── requirements.txt          # Python dependencies
├── .dockerignore
├── .gitignore
│
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI app entry point
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── correction.py     # /api/correct endpoint
│   │   ├── completion.py     # /api/complete endpoint
│   │   └── ngrams.py         # /api/ngrams + /api/perplexity endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── preprocessor.py   # Tokenization, corpus loading
│   │   ├── spelling.py       # Spelling corrector (edits1, candidates, correction)
│   │   ├── bigram.py         # Bigram model, sentence completion
│   │   └── language_model.py # N-gram counts, MLE, Laplace, Add-k, Backoff, Perplexity
│   └── data/
│       └── default_corpus.txt  # A built-in sample corpus (200+ lines of natural English)
│
└── frontend/
    ├── index.html            # Main UI (single HTML file, no build step needed)
    ├── style.css             # Clean, modern styling
    └── app.js                # Frontend JavaScript logic
```

---

## Step-by-Step Build Instructions

### STEP 1 — Create the project root and git repo

```bash
mkdir nlp-playground
cd nlp-playground
git init
```

---

### STEP 2 — Write `requirements.txt`

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
python-multipart==0.0.9
nltk==3.8.1
requests==2.31.0
pydantic==2.7.1
```

---

### STEP 3 — Write `app/data/default_corpus.txt`

Write a realistic 250-line English corpus covering general topics (nature, technology, education, daily life). Each line is one sentence. This is the default training corpus. Make it diverse enough for bigrams to be meaningful. Example lines:
```
The quick brown fox jumps over the lazy dog.
Natural language processing is a fascinating field of computer science.
Students learn to build applications using Python every semester.
...
```
Write at least 250 varied, grammatically correct sentences.

---

### STEP 4 — Write `app/core/preprocessor.py`

```python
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
```

---

### STEP 5 — Write `app/core/spelling.py`

Implement a full spelling corrector class:

```python
"""
Spelling corrector using edit-distance candidates + frequency-based probability.
Based on Peter Norvig's spell corrector algorithm.
"""
from collections import Counter
from .preprocessor import tokenize


class SpellingCorrector:
    def __init__(self, corpus_text: str):
        self.words_freq = Counter(tokenize(corpus_text))
        self._total = sum(self.words_freq.values())

    def probability(self, word: str) -> float:
        return self.words_freq[word] / self._total if self._total else 0.0

    def edits1(self, word: str) -> set[str]:
        letters  = "abcdefghijklmnopqrstuvwxyz"
        splits   = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes  = [L + R[1:]       for L, R in splits if R]
        replaces = [L + c + R[1:]   for L, R in splits if R for c in letters]
        inserts  = [L + c + R       for L, R in splits for c in letters]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        return set(deletes + replaces + inserts + transposes)

    def edits2(self, word: str) -> set[str]:
        return {e2 for e1 in self.edits1(word) for e2 in self.edits1(e1)}

    def known(self, words: list[str]) -> set[str]:
        return {w for w in words if w in self.words_freq}

    def candidates(self, word: str) -> set[str]:
        return (
            self.known([word])
            or self.known(self.edits1(word))
            or self.known(self.edits2(word))
            or {word}
        )

    def correct_word(self, word: str) -> str:
        return max(self.candidates(word.lower()), key=self.probability)

    def correct_sentence(self, sentence: str) -> dict:
        """
        Returns:
          {
            "original": sentence,
            "corrected": corrected sentence string,
            "changes": [{"original": w, "corrected": c, "changed": bool}, ...]
          }
        """
        original_words = sentence.split()
        changes = []
        corrected_words = []
        for word in original_words:
            corrected = self.correct_word(word)
            changed = corrected != word.lower()
            changes.append({"original": word, "corrected": corrected, "changed": changed})
            corrected_words.append(corrected)
        return {
            "original": sentence,
            "corrected": " ".join(corrected_words),
            "changes": changes,
        }
```

---

### STEP 6 — Write `app/core/bigram.py`

```python
"""
Bigram language model for sentence completion.
"""
import random
from collections import defaultdict
from .preprocessor import tokenize


class BigramModel:
    def __init__(self, corpus_text: str):
        word_list = tokenize(corpus_text)
        self.bigrams: dict[str, list[str]] = defaultdict(list)
        for i in range(len(word_list) - 1):
            self.bigrams[word_list[i]].append(word_list[i + 1])

    def next_word(self, word: str) -> str | None:
        """Return a random next word, or None if unseen."""
        word = word.lower()
        if word in self.bigrams:
            return random.choice(self.bigrams[word])
        return None

    def top_next_words(self, word: str, n: int = 5) -> list[dict]:
        """Return top-n most frequent next words with counts."""
        word = word.lower()
        if word not in self.bigrams:
            return []
        freq = {}
        for w in self.bigrams[word]:
            freq[w] = freq.get(w, 0) + 1
        total = sum(freq.values())
        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:n]
        return [{"word": w, "count": c, "probability": round(c / total, 4)} for w, c in sorted_words]

    def complete_sentence(self, sentence: str, max_words: int = 5) -> str:
        """Greedily complete a sentence by appending predicted words."""
        words = sentence.strip().lower().split()
        for _ in range(max_words):
            nw = self.next_word(words[-1])
            if nw is None:
                break
            words.append(nw)
        return " ".join(words)
```

---

### STEP 7 — Write `app/core/language_model.py`

```python
"""
N-gram language model: MLE, Laplace, Add-k, Backoff, Perplexity.
"""
import math
from collections import Counter
from .preprocessor import tokenize


class NgramLanguageModel:
    def __init__(self, corpus_text: str):
        word_list = tokenize(corpus_text)
        self.word_list = word_list
        self.vocab = set(word_list)
        self.V = len(self.vocab)

        pairs = list(zip(word_list, word_list[1:]))
        self.unigram_counts: Counter = Counter(word_list)
        self.bigram_counts: Counter  = Counter(pairs)
        self.total_words = len(word_list)

    # ---- Probability functions ----

    def mle_prob(self, w1: str, w2: str) -> float:
        denom = self.unigram_counts[w1]
        return self.bigram_counts[(w1, w2)] / denom if denom else 0.0

    def laplace_prob(self, w1: str, w2: str) -> float:
        return (self.bigram_counts[(w1, w2)] + 1) / (self.unigram_counts[w1] + self.V)

    def add_k_prob(self, w1: str, w2: str, k: float = 0.5) -> float:
        return (self.bigram_counts[(w1, w2)] + k) / (self.unigram_counts[w1] + k * self.V)

    def backoff_prob(self, w1: str, w2: str) -> float:
        if self.bigram_counts[(w1, w2)] > 0:
            return self.mle_prob(w1, w2)
        return self.unigram_counts[w2] / self.total_words if self.total_words else 0.0

    # ---- Sentence probability ----

    def sentence_prob(self, sentence: str, method: str = "mle") -> float:
        ws = tokenize(sentence)
        if len(ws) < 2:
            return 0.0
        prob_fn = {"mle": self.mle_prob, "laplace": self.laplace_prob, "backoff": self.backoff_prob}.get(method, self.mle_prob)
        prob = 1.0
        for i in range(len(ws) - 1):
            p = prob_fn(ws[i], ws[i + 1])
            if p == 0:
                return 0.0
            prob *= p
        return prob

    def log_prob(self, sentence: str, method: str = "laplace") -> float:
        ws = tokenize(sentence)
        if len(ws) < 2:
            return float("-inf")
        prob_fn = {"mle": self.mle_prob, "laplace": self.laplace_prob,
                   "add_k": self.add_k_prob, "backoff": self.backoff_prob}.get(method, self.laplace_prob)
        lp = 0.0
        for i in range(len(ws) - 1):
            p = prob_fn(ws[i], ws[i + 1])
            lp += math.log(p) if p > 0 else float("-inf")
        return lp

    def perplexity(self, sentence: str, method: str = "laplace") -> float:
        ws = tokenize(sentence)
        N = len(ws)
        if N < 2:
            return float("inf")
        lp = self.log_prob(sentence, method)
        if lp == float("-inf"):
            return float("inf")
        return round(math.exp(-lp / N), 4)

    # ---- Ngram stats for a sentence ----

    def get_ngram_stats(self, sentence: str) -> dict:
        ws = tokenize(sentence)
        bigrams = list(zip(ws, ws[1:]))
        stats = []
        for w1, w2 in bigrams:
            stats.append({
                "bigram": f"{w1} → {w2}",
                "count": self.bigram_counts[(w1, w2)],
                "mle":     round(self.mle_prob(w1, w2), 6),
                "laplace": round(self.laplace_prob(w1, w2), 6),
                "add_k":   round(self.add_k_prob(w1, w2), 6),
                "backoff": round(self.backoff_prob(w1, w2), 6),
            })
        return {
            "tokens": ws,
            "bigrams": stats,
            "perplexity": {
                "mle":     self.perplexity(sentence, "mle"),
                "laplace": self.perplexity(sentence, "laplace"),
                "add_k":   self.perplexity(sentence, "add_k"),
                "backoff": self.perplexity(sentence, "backoff"),
            }
        }
```

---

### STEP 8 — Write the FastAPI routers

#### `app/routers/correction.py`
```python
from fastapi import APIRouter, Body
from app.core.spelling import SpellingCorrector
from app.state import get_corrector

router = APIRouter(prefix="/api", tags=["correction"])

@router.post("/correct")
def correct_sentence(sentence: str = Body(..., embed=True)):
    corrector = get_corrector()
    return corrector.correct_sentence(sentence)
```

#### `app/routers/completion.py`
```python
from fastapi import APIRouter, Body
from app.state import get_bigram_model, get_corrector

router = APIRouter(prefix="/api", tags=["completion"])

@router.post("/complete")
def complete_sentence(sentence: str = Body(..., embed=True), max_words: int = Body(5, embed=True)):
    corrector  = get_corrector()
    corrected  = corrector.correct_sentence(sentence)["corrected"]
    model      = get_bigram_model()
    completed  = model.complete_sentence(corrected, max_words=max_words)
    top_next   = model.top_next_words(corrected.split()[-1], n=5)
    return {
        "input":     sentence,
        "corrected": corrected,
        "completed": completed,
        "top_next_words": top_next,
    }
```

#### `app/routers/ngrams.py`
```python
from fastapi import APIRouter, Body
from app.state import get_lm

router = APIRouter(prefix="/api", tags=["ngrams"])

@router.post("/ngrams")
def ngram_stats(sentence: str = Body(..., embed=True)):
    lm = get_lm()
    return lm.get_ngram_stats(sentence)

@router.post("/perplexity")
def perplexity(sentence: str = Body(..., embed=True)):
    lm = get_lm()
    return {
        "sentence": sentence,
        "perplexity": {
            "mle":     lm.perplexity(sentence, "mle"),
            "laplace": lm.perplexity(sentence, "laplace"),
            "add_k":   lm.perplexity(sentence, "add_k"),
            "backoff": lm.perplexity(sentence, "backoff"),
        }
    }
```

---

### STEP 9 — Write `app/state.py`

This module holds a singleton of each model, loaded once at startup.

```python
"""
Global model state — loaded once at startup, shared across requests.
Supports hot-swapping corpus via /api/upload-corpus endpoint.
"""
from app.core.preprocessor import load_corpus
from app.core.spelling import SpellingCorrector
from app.core.bigram import BigramModel
from app.core.language_model import NgramLanguageModel

_corpus_text: str = ""
_corrector: SpellingCorrector | None = None
_bigram_model: BigramModel | None = None
_lm: NgramLanguageModel | None = None


def init_models(corpus_text: str | None = None):
    global _corpus_text, _corrector, _bigram_model, _lm
    if corpus_text is None:
        corpus_text = load_corpus()
    _corpus_text = corpus_text
    _corrector   = SpellingCorrector(corpus_text)
    _bigram_model = BigramModel(corpus_text)
    _lm          = NgramLanguageModel(corpus_text)


def get_corrector() -> SpellingCorrector:
    if _corrector is None:
        init_models()
    return _corrector


def get_bigram_model() -> BigramModel:
    if _bigram_model is None:
        init_models()
    return _bigram_model


def get_lm() -> NgramLanguageModel:
    if _lm is None:
        init_models()
    return _lm


def get_corpus_info() -> dict:
    lm = get_lm()
    return {
        "total_words": lm.total_words,
        "vocabulary_size": lm.V,
        "unique_bigrams": len(lm.bigram_counts),
    }
```

---

### STEP 10 — Write `app/main.py`

```python
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from app.routers import correction, completion, ngrams
from app import state

app = FastAPI(title="NLP Playground", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(correction.router)
app.include_router(completion.router)
app.include_router(ngrams.router)

# Serve frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.on_event("startup")
def startup_event():
    state.init_models()
    print("✅ NLP models loaded successfully.")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.post("/api/upload-corpus")
async def upload_corpus(file: UploadFile = File(...)):
    content = await file.read()
    text = content.decode("utf-8")
    state.init_models(corpus_text=text)
    info = state.get_corpus_info()
    return {"message": "Corpus loaded successfully.", **info}


@app.get("/api/corpus-info")
def corpus_info():
    return state.get_corpus_info()


@app.get("/api/health")
def health():
    return {"status": "ok"}
```

---

### STEP 11 — Write the Frontend

#### `frontend/index.html`

Build a clean, modern, single-page HTML app. It must have these four tabs/sections:

1. **Spell Correct** — Text input → POST /api/correct → show corrected sentence with changed words highlighted in orange, unchanged in green.

2. **Complete Sentence** — Text input → POST /api/complete → show corrected + completed sentence, and a bar chart (pure CSS, no libraries) of the top 5 next-word predictions with probabilities.

3. **N-gram Analysis** — Text input → POST /api/ngrams → show a table of each bigram with columns: Bigram, Count, MLE, Laplace, Add-k, Backoff. Below the table show perplexity scores for all 4 methods as styled stat cards.

4. **Upload Corpus** — File input (`.txt`) → POST /api/upload-corpus → show success message with corpus stats (total words, vocab size, unique bigrams).

Design requirements:
- Color scheme: dark navy sidebar + white main area
- Responsive layout
- Show a loading spinner while waiting for API responses
- Show the corpus info (words, vocab, bigrams) in the sidebar footer
- No external CSS or JS libraries — pure vanilla HTML/CSS/JS only
- The app must look professional and polished

#### `frontend/style.css`
Write comprehensive CSS for the above layout. Use CSS variables for the color scheme.

#### `frontend/app.js`
Write the complete JavaScript for all four tabs. Use `fetch()` with `async/await`. Handle errors gracefully with user-visible error messages.

---

### STEP 12 — Write `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY frontend/ ./frontend/

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

### STEP 13 — Write `docker-compose.yml`

```yaml
version: "3.9"

services:
  nlp-playground:
    build: .
    container_name: nlp-playground
    ports:
      - "8000:8000"
    volumes:
      - ./app/data:/app/app/data
    restart: unless-stopped
    environment:
      - PYTHONUNBUFFERED=1
```

---

### STEP 14 — Write `.dockerignore`

```
__pycache__
*.pyc
*.pyo
.env
.git
.gitignore
*.egg-info
dist/
build/
.pytest_cache/
```

---

### STEP 15 — Write `.gitignore`

```
__pycache__/
*.py[cod]
*.so
.env
venv/
.venv/
dist/
build/
*.egg-info/
.pytest_cache/
.DS_Store
*.log
```

---

### STEP 16 — Write `README.md`

Write a thorough README with:

**Sections:**
1. **Project Overview** — what it does, which NLP concepts it demonstrates
2. **Features** — bullet list of all 4 main features
3. **Tech Stack** — Python 3.11, FastAPI, NLTK, Uvicorn, Vanilla JS
4. **Prerequisites** — Python 3.11+, Docker & Docker Compose (optional)
5. **Running with Docker** (recommended)
   ```bash
   git clone <repo-url>
   cd nlp-playground
   docker compose up --build
   # Open http://localhost:8000
   ```
6. **Running without Docker**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload --port 8000
   # Open http://localhost:8000
   ```
7. **API Reference** — document all endpoints with example request/response JSON
8. **Project Structure** — the full folder tree with one-line descriptions
9. **NLP Concepts Used** — brief explanation of each concept (bigrams, edit distance, perplexity, smoothing)
10. **Lab Connection** — explain how this project implements Lab 5A and 5B tasks

---

### STEP 17 — Copy `agent.md` into repo root

Copy the contents of this file into `nlp-playground/agent.md`.

---

### STEP 18 — Final verification checklist

Before finishing, verify:

- [ ] All Python files have correct imports and no circular imports
- [ ] `app/state.py` correctly initializes all models at startup
- [ ] FastAPI app starts without errors (`uvicorn app.main:app`)
- [ ] All 4 API endpoints return correct JSON responses
- [ ] Frontend correctly calls all endpoints and renders results
- [ ] Dockerfile builds successfully
- [ ] `docker compose up --build` starts the app and serves it at port 8000
- [ ] `README.md` contains accurate run instructions for both methods
- [ ] `.gitignore` and `.dockerignore` are present
- [ ] `default_corpus.txt` has at least 250 sentences

---

## Important Notes

- **Do not** use any frontend framework (no React, Vue, Angular). Pure HTML/CSS/JS only.
- **Do not** use any database. All state is in-memory.
- **Do not** hardcode paths — use `pathlib.Path(__file__).parent` for relative paths.
- The app must work **both with and without Docker** using the exact commands in the README.
- All `__init__.py` files must be present in every Python package folder.
- The frontend must be fully functional with no browser console errors.
- Use type hints throughout all Python code.
- Keep the code clean, commented, and readable — this is a student submission.
