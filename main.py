
import torch
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from chat import LearnMindChat

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="LearnMind AI",
    description="Independent experimental AI",
    version="2.0.0"
)

ai = None

@app.on_event("startup")
def startup():
    global ai
    ai = LearnMindChat()

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_ready": ai is not None and ai.ready,
        "engine": "LearnMind Local Model"
    }

@app.post("/chat")
def chat(request: ChatRequest):
    if ai is None or not ai.ready:
        raise HTTPException(
            status_code=503,
            detail="LearnMind model is not trained yet."
        )

    return {
        "answer": ai.ask(request.message),
        "model": "LearnMind Local Model"
    }
