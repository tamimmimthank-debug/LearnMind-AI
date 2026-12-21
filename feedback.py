
import json
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent


class LearnMindFeedback:

    def __init__(self, filename="feedback_data.json"):
        self.filename = BASE_DIR / filename
        self.feedback = self.load()

    def load(self):
        try:
            if self.filename.exists():
                with open(self.filename, "r", encoding="utf-8") as file:
                    data = json.load(file)
                    return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            pass

        return []

    def save(self):
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.filename.with_suffix(".json.tmp")

        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(
                self.feedback,
                file,
                ensure_ascii=False,
                indent=2
            )

        temp_path.replace(self.filename)

    def add(self, question, answer, correction, user_id="anonymous"):
        if not all([
            question and question.strip(),
            answer and answer.strip(),
            correction and correction.strip()
        ]):
            return False

        record = {
            "id": len(self.feedback) + 1,
            "user_id": str(user_id),
            "question": question.strip(),
            "original_answer": answer.strip(),
            "correction": correction.strip(),
            "status": "pending",
            "source": None,
            "verification_note": "",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "verified_at": None
        }

        self.feedback.append(record)
        self.save()

        return record["id"]

    def verify(self, index, is_correct, source=None, note=None):
        record = next(
            (
                item for item in self.feedback
                if item.get("id") == index
            ),
            None
        )

        if record is None or record.get("status") != "pending":
            return False

        if is_correct and not (source and source.strip()):
            return False

        record["status"] = (
            "verified" if is_correct else "rejected"
        )
        record["source"] = source.strip() if source else None
        record["verification_note"] = note or ""
        record["verified_at"] = datetime.now(timezone.utc).isoformat()

        self.save()
        return True

    def get_all(self):
        return self.feedback

    def get_pending(self):
        return [
            item for item in self.feedback
            if item.get("status") == "pending"
        ]

    def get_verified(self):
        return [
            item for item in self.feedback
            if item.get("status") == "verified"
        ]

    def get_rejected(self):
        return [
            item for item in self.feedback
            if item.get("status") == "rejected"
        ]

    def statistics(self):
        return {
            "total": len(self.feedback),
            "pending": len(self.get_pending()),
            "verified": len(self.get_verified()),
            "rejected": len(self.get_rejected())
        }
