from fastapi import APIRouter, Body
from app.state import get_bigram_model, get_corrector

router = APIRouter(prefix="/api", tags=["completion"])


@router.post("/complete")
def complete_sentence(
    sentence: str = Body(..., embed=True),
    max_words: int = Body(5, embed=True),
):
    corrector = get_corrector()
    corrected = corrector.correct_sentence(sentence)["corrected"]
    model = get_bigram_model()
    completed = model.complete_sentence(corrected, max_words=max_words)
    top_next = model.top_next_words(corrected.split()[-1], n=5)
    return {
        "input": sentence,
        "corrected": corrected,
        "completed": completed,
        "top_next_words": top_next,
    }
