# NLP Playground

An interactive web application that demonstrates core Natural Language Processing concepts including spelling correction, sentence completion, n-gram analysis, and smoothing technique comparison.

## Features

- **Spelling Correction** — Corrects misspelled words using edit-distance candidates and corpus word frequency (Norvig's algorithm)
- **Sentence Completion** — Predicts next words using a bigram language model with top-5 predictions and probability visualization
- **N-gram Analysis** — Computes bigram probabilities using MLE, Laplace, Add-k, and Backoff smoothing with a detailed comparison table
- **Perplexity Evaluation** — Measures model quality across all four smoothing methods
- **Custom Corpus Upload** — Upload your own .txt corpus to retrain all models on the fly

## Tech Stack

- **Backend:** Python 3.11, FastAPI, Uvicorn
- **NLP:** NLTK, custom n-gram and spelling models
- **Frontend:** Vanilla HTML, CSS, JavaScript (no frameworks)
- **Deployment:** Docker & Docker Compose

## Prerequisites

- Python 3.11+ (for native run)
- Docker & Docker Compose (for containerized run, optional)

## Running with Docker (Recommended)

```bash
git clone <repo-url>
cd nlp-playground
docker compose up --build
# Open http://localhost:8000
```

## Running without Docker

```bash
cd nlp-playground
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# Open http://localhost:8000
```

## API Reference

### `GET /api/health`
Health check.
```json
{ "status": "ok" }
```

### `GET /api/corpus-info`
Returns current corpus statistics.
```json
{
  "total_words": 4523,
  "vocabulary_size": 1287,
  "unique_bigrams": 3891
}
```

### `POST /api/correct`
Corrects spelling in a sentence.

**Request:**
```json
{ "sentence": "tha quik brwn fox" }
```
**Response:**
```json
{
  "original": "tha quik brwn fox",
  "corrected": "the quick brown fox",
  "changes": [
    { "original": "tha", "corrected": "the", "changed": true },
    { "original": "quik", "corrected": "quick", "changed": true },
    { "original": "brwn", "corrected": "brown", "changed": true },
    { "original": "fox", "corrected": "fox", "changed": false }
  ]
}
```

### `POST /api/complete`
Completes a sentence using the bigram model.

**Request:**
```json
{ "sentence": "the students learn", "max_words": 5 }
```
**Response:**
```json
{
  "input": "the students learn",
  "corrected": "the students learn",
  "completed": "the students learn to build applications using",
  "top_next_words": [
    { "word": "to", "count": 3, "probability": 0.75 },
    { "word": "about", "count": 1, "probability": 0.25 }
  ]
}
```

### `POST /api/ngrams`
Returns bigram statistics and perplexity for a sentence.

**Request:**
```json
{ "sentence": "natural language processing" }
```
**Response:**
```json
{
  "tokens": ["natural", "language", "processing"],
  "bigrams": [
    {
      "bigram": "natural -> language",
      "count": 2,
      "mle": 0.5,
      "laplace": 0.001,
      "add_k": 0.002,
      "backoff": 0.5
    }
  ],
  "perplexity": {
    "mle": 12.34,
    "laplace": 456.78,
    "add_k": 234.56,
    "backoff": 15.67
  }
}
```

### `POST /api/perplexity`
Returns perplexity scores only.

**Request:**
```json
{ "sentence": "the cat sat on the mat" }
```
**Response:**
```json
{
  "sentence": "the cat sat on the mat",
  "perplexity": {
    "mle": 0.0,
    "laplace": 789.12,
    "add_k": 456.78,
    "backoff": 23.45
  }
}
```

### `POST /api/upload-corpus`
Upload a .txt file to replace the default corpus. Uses multipart form data with field name `file`.

**Response:**
```json
{
  "message": "Corpus loaded successfully.",
  "total_words": 5000,
  "vocabulary_size": 1500,
  "unique_bigrams": 4200
}
```

## Project Structure

```
nlp-playground/
├── agent.md                  # Build instructions
├── README.md                 # This file
├── docker-compose.yml        # Docker Compose config
├── Dockerfile                # Docker build instructions
├── requirements.txt          # Python dependencies
├── .dockerignore
├── .gitignore
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI app entry point
│   ├── state.py              # Singleton model state management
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
│       └── default_corpus.txt  # Built-in sample corpus (250+ sentences)
└── frontend/
    ├── index.html            # Main UI
    ├── style.css             # Styling
    └── app.js                # Frontend JavaScript logic
```

## NLP Concepts Used

- **Edit Distance** — Measures the minimum number of single-character operations (insert, delete, replace, transpose) needed to transform one word into another. Used for spelling correction candidates.
- **Bigram Model** — A statistical language model that predicts the next word based on the previous word. Uses conditional probability P(w2|w1).
- **N-gram Probabilities** — Frequency-based estimates of word sequence likelihood.
- **MLE (Maximum Likelihood Estimation)** — Raw count-based probability: P(w2|w1) = C(w1,w2) / C(w1).
- **Laplace Smoothing** — Adds 1 to all counts to handle unseen bigrams: P(w2|w1) = (C(w1,w2)+1) / (C(w1)+V).
- **Add-k Smoothing** — Generalizes Laplace by adding a fraction k instead of 1.
- **Backoff Smoothing** — Falls back to unigram probability when bigram count is zero.
- **Perplexity** — Measures how well a probability model predicts a sample. Lower perplexity indicates a better model fit.

## Lab Connection

This project implements the concepts from **Lab 5A** and **Lab 5B**:

- **Lab 5A:** Spelling correction using edit distance, candidate generation (edits1, edits2), and frequency-based word selection from a corpus.
- **Lab 5B:** Bigram language modeling, sentence completion, n-gram probability computation (MLE, Laplace, Add-k, Backoff), and perplexity evaluation for comparing smoothing techniques.

The interactive web interface allows hands-on experimentation with all these concepts using a real corpus.
