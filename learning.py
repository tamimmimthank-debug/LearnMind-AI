
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent
DB_NAME = BASE_DIR / "learnmind.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_learning():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS learning_experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                feedback TEXT DEFAULT '',
                status TEXT DEFAULT 'experience',
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS learning_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                source TEXT NOT NULL,
                verification_note TEXT DEFAULT '',
                verified INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)


def save_experience(user_id, question, answer):
    if not all([user_id, question, answer]):
        return False

    initialize_learning()

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO learning_experiences
            (user_id, question, answer, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            str(user_id), question.strip(), answer.strip(),
            datetime.now(timezone.utc).isoformat()
        ))

    return True


def save_feedback(user_id, question, answer, feedback):
    if not all([user_id, question, answer, feedback]):
        return False

    initialize_learning()

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO learning_experiences
            (user_id, question, answer, feedback, status, created_at)
            VALUES (?, ?, ?, ?, 'pending', ?)
        """, (
            str(user_id), question.strip(), answer.strip(),
            feedback.strip(), datetime.now(timezone.utc).isoformat()
        ))

    return True


def verify_feedback(record_id, approved, source, note=""):
    if not source or not source.strip():
        return False

    initialize_learning()

    with get_connection() as conn:
        row = conn.execute("""
            SELECT question, feedback
            FROM learning_experiences
            WHERE id = ? AND status = 'pending'
        """, (record_id,)).fetchone()

        if row is None:
            return False

        if approved:
            conn.execute("""
                INSERT INTO learning_knowledge
                (question, answer, source, verification_note,
                 verified, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
            """, (
                row["question"], row["feedback"], source.strip(),
                note.strip(), datetime.now(timezone.utc).isoformat()
            ))

        conn.execute("""
            UPDATE learning_experiences
            SET status = ?
            WHERE id = ?
        """, ("verified" if approved else "rejected", record_id))

    return True


def find_knowledge(question):
    initialize_learning()

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT question, answer, source
            FROM learning_knowledge
            WHERE verified = 1
            ORDER BY id DESC
        """).fetchall()

    for row in rows:
        if row["question"].strip().casefold() == question.strip().casefold():
            return dict(row)

    return None


def get_learning_history(user_id, limit=20):
    initialize_learning()
    limit = max(1, min(int(limit), 100))

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT question, answer, feedback, status, created_at
            FROM learning_experiences
            WHERE user_id = ?
            ORDER BY id DESC LIMIT ?
        """, (str(user_id), limit)).fetchall()

    return [dict(row) for row in rows]


def get_pending_feedback(limit=50):
    initialize_learning()
    limit = max(1, min(int(limit), 100))

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id, user_id, question, answer, feedback, created_at
            FROM learning_experiences
            WHERE status = 'pending'
            ORDER BY id DESC LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_learning_statistics():
    initialize_learning()

    with get_connection() as conn:
        experiences = conn.execute(
            "SELECT COUNT(*) FROM learning_experiences"
        ).fetchone()[0]

        pending = conn.execute(
            "SELECT COUNT(*) FROM learning_experiences WHERE status='pending'"
        ).fetchone()[0]

        verified = conn.execute(
            "SELECT COUNT(*) FROM learning_knowledge WHERE verified=1"
        ).fetchone()[0]

        rejected = conn.execute(
            "SELECT COUNT(*) FROM learning_experiences WHERE status='rejected'"
        ).fetchone()[0]

    return {
        "total_experiences": experiences,
        "pending_feedback": pending,
        "verified_knowledge": verified,
        "rejected_feedback": rejected
    }


initialize_learning()
