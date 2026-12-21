
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from chat import LearnMindChat

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="LearnMind AI",
    description="Independent Learning AI System",
    version="3.0.0"
)

ai = None


@app.on_event("startup")
def startup():
    global ai
    ai = LearnMindChat()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    user_id: str = Field(default="anonymous", max_length=100)


class FeedbackRequest(BaseModel):
    user_id: str = Field(default="anonymous", max_length=100)
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=5000)
    correction: str = Field(min_length=1, max_length=5000)


class VerifyRequest(BaseModel):
    feedback_id: int = Field(gt=0)
    approved: bool
    source: str = Field(default="", max_length=1000)
    note: str = Field(default="", max_length=2000)


def require_admin(token):
    admin_token = os.environ.get("LEARNMIND_ADMIN_TOKEN")

    if not admin_token:
        raise HTTPException(
            status_code=503,
            detail="Admin verification is not configured."
        )

    if not token or not secrets.compare_digest(token, admin_token):
        raise HTTPException(
            status_code=403,
            detail="Access denied."
        )


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_ready": ai is not None and ai.ready,
        "engine": "LearnMind Learning Engine",
        "version": "3.0.0"
    }


@app.post("/chat")
def chat(request: ChatRequest):
    if ai is None or not ai.ready:
        raise HTTPException(
            status_code=503,
            detail="LearnMind AI is not ready."
        )

    answer = ai.ask(
        request.message,
        user_id=request.user_id
    )

    return {
        "answer": answer,
        "model": "LearnMind AI"
    }


@app.post("/feedback")
def submit_feedback(request: FeedbackRequest):
    if ai is None:
        raise HTTPException(
            status_code=503,
            detail="AI is not ready."
        )

    feedback_id = ai.add_feedback(
        question=request.question,
        answer=request.answer,
        correction=request.correction,
        user_id=request.user_id
    )

    if not feedback_id:
        raise HTTPException(
            status_code=400,
            detail="Feedback could not be saved."
        )

    return {
        "success": True,
        "feedback_id": feedback_id,
        "status": "pending",
        "message": "Correction submitted for review."
    }


@app.get("/admin/feedback/pending")
def pending_feedback(
    x_admin_token: str = Header(default="")
):
    require_admin(x_admin_token)

    if ai is None:
        raise HTTPException(status_code=503, detail="AI is not ready.")

    return {
        "pending": ai.get_pending_feedback()
    }


@app.post("/admin/feedback/verify")
def verify_feedback(
    request: VerifyRequest,
    x_admin_token: str = Header(default="")
):
    require_admin(x_admin_token)

    if ai is None:
        raise HTTPException(status_code=503, detail="AI is not ready.")

    if request.approved and not request.source.strip():
        raise HTTPException(
            status_code=400,
            detail="A verification source is required."
        )

    result = ai.verify_feedback(
        feedback_id=request.feedback_id,
        is_correct=request.approved,
        source=request.source,
        note=request.note
    )

    if not result:
        raise HTTPException(
            status_code=400,
            detail="Feedback verification failed."
        )

    return {
        "success": True,
        "status": "verified" if request.approved else "rejected"
    }


@app.get("/admin/statistics")
def statistics(
    x_admin_token: str = Header(default="")
):
    require_admin(x_admin_token)

    if ai is None:
        raise HTTPException(status_code=503, detail="AI is not ready.")

    return ai.get_statistics()
