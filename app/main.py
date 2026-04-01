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
    print("NLP models loaded successfully.")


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
