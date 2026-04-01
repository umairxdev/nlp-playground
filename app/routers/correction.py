from fastapi import APIRouter, Body
from app.state import get_corrector

router = APIRouter(prefix="/api", tags=["correction"])


@router.post("/correct")
def correct_sentence(sentence: str = Body(..., embed=True)):
    corrector = get_corrector()
    return corrector.correct_sentence(sentence)
