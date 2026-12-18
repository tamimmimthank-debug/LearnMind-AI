
import os
import httpx
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from memory import initialize_memory, save_memory, get_memories
from learning import initialize_learning, save_feedback
from evaluation import initialize_evaluation

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="LearnMind AI",
    description="Self-Learning AI Assistant",
    version="1.0.0"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

@app.on_event("startup")
def startup():
    initialize_memory()
    initialize_learning()
    initialize_evaluation()

class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=8000)

class FeedbackRequest(BaseModel):
    user_id: str
    question: str
    answer: str
    feedback: str

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/chat")
async def chat(request: ChatRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured"
        )

    memories = get_memories(request.user_id, limit=5)

    memory_text = "\n".join(
        item["content"] for item in memories
    )

    payload = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You are LearnMind AI. "
                        "Reply in the user's language. "
                        "Be helpful, accurate and honest. "
                        "Use relevant saved memories.\n"
                        + memory_text
                    )
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": request.message}
                ]
            }
        ],
        "generationConfig": {
            "maxOutputTokens": 500
        }
    }

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }

    url = (
        "https://generativelanguage.googleapis.com/"
        "v1beta/models/" + MODEL + ":generateContent"
    )

    try:
        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                url,
                headers=headers,
                json=payload
            )

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail="Gemini API error: " + response.text[:300]
            )

        data = response.json()
        answer = data["candidates"][0]["content"]["parts"][0]["text"]

        save_memory(
            request.user_id,
            "User: " + request.message + "\nAI: " + answer
        )

        return {
            "answer": answer,
            "model": MODEL
        }

    except HTTPException:
        raise
    except (httpx.HTTPError, KeyError, IndexError, TypeError):
        raise HTTPException(
            status_code=502,
            detail="Gemini connection failed"
        )

@app.post("/feedback")
def feedback(request: FeedbackRequest):
    result = save_feedback(
        request.user_id,
        request.question,
        request.answer,
        request.feedback
    )

    if not result:
        raise HTTPException(
            status_code=400,
            detail="Feedback could not be saved"
        )

    return {
        "status": "saved",
        "message": "Feedback stored for review"
    }
