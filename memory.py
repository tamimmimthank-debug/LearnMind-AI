
import sqlite3
from datetime import datetime, timezone

DB_NAME = "learnmind.db"

def get_connection():
    return sqlite3.connect(DB_NAME)

def initialize_memory():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def save_memory(user_id, content):
    if not user_id or not content or not content.strip():
        return False

    initialize_memory()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO memories
            (user_id, content, created_at)
            VALUES (?, ?, ?)
            """,
            (
                user_id,
                content.strip(),
                datetime.now(timezone.utc).isoformat()
            )
        )

    return True

def get_memories(user_id, limit=20):
    initialize_memory()

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT content, created_at
            FROM memories
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit)
        ).fetchall()

    return [
        {
            "content": row[0],
            "created_at": row[1]
        }
        for row in rows
    ]
