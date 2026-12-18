
import sqlite3
from datetime import datetime, timezone

DB_NAME = "learnmind.db"

def initialize_learning():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS learning_experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                feedback TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def save_feedback(user_id, question, answer, feedback):
    if not all([
        user_id,
        question,
        answer,
        feedback
    ]):
        return False

    initialize_learning()

    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            """
            INSERT INTO learning_experiences
            (user_id, question, answer, feedback, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_id,
                question,
                answer,
                feedback,
                datetime.now(timezone.utc).isoformat()
            )
        )

    return True

def get_learning_history(user_id, limit=20):
    initialize_learning()

    with sqlite3.connect(DB_NAME) as conn:
        rows = conn.execute(
            """
            SELECT question, answer, feedback, created_at
            FROM learning_experiences
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit)
        ).fetchall()

    return [
        {
            "question": row[0],
            "answer": row[1],
            "feedback": row[2],
            "created_at": row[3]
        }
        for row in rows
    ]
