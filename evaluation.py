
import sqlite3
from datetime import datetime, timezone

DB_NAME = "learnmind.db"

def initialize_evaluation():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                test_name TEXT NOT NULL,
                score REAL NOT NULL,
                notes TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def save_evaluation(user_id, test_name, score, notes=""):
    if not user_id or not test_name:
        return False

    if not 0 <= float(score) <= 100:
        return False

    initialize_evaluation()

    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            """
            INSERT INTO evaluations
            (user_id, test_name, score, notes, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_id,
                test_name,
                float(score),
                notes,
                datetime.now(timezone.utc).isoformat()
            )
        )

    return True

def get_evaluations(user_id, limit=20):
    initialize_evaluation()

    with sqlite3.connect(DB_NAME) as conn:
        rows = conn.execute(
            """
            SELECT test_name, score, notes, created_at
            FROM evaluations
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit)
        ).fetchall()

    return [
        {
            "test_name": row[0],
            "score": row[1],
            "notes": row[2],
            "created_at": row[3]
        }
        for row in rows
    ]
