"""
Global model state -- loaded once at startup, shared across requests.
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
    _corrector = SpellingCorrector(corpus_text)
    _bigram_model = BigramModel(corpus_text)
    _lm = NgramLanguageModel(corpus_text)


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
