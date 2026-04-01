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
            "mle": lm.perplexity(sentence, "mle"),
            "laplace": lm.perplexity(sentence, "laplace"),
            "add_k": lm.perplexity(sentence, "add_k"),
            "backoff": lm.perplexity(sentence, "backoff"),
        },
    }
