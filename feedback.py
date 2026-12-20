
import json
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent


class LearnMindFeedback:

    def __init__(self, filename="feedback_data.json"):
        self.filename = Path(filename)

        if not self.filename.is_absolute():
            self.filename = BASE_DIR / self.filename

        self.data = []
        self.load()

    def load(self):
        if not self.filename.exists():
            self.data = []
            return

        try:
            with open(self.filename, "r", encoding="utf-8") as file:
                saved_data = json.load(file)

            self.data = saved_data if isinstance(saved_data, list) else []

        except (json.JSONDecodeError, OSError) as error:
            print("Feedback loading error:", error)
            self.data = []

    def save(self):
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.filename.with_name(
            self.filename.name + ".tmp"
        )

        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(
                self.data,
                file,
                ensure_ascii=False,
                indent=2
            )
            file.flush()

        temp_path.replace(self.filename)

    def add(self, question, answer, correction):
        question = str(question).strip()
        answer = str(answer).strip()
        correction = str(correction).strip()

        if not question or not correction:
            return False

        record = {
            "question": question,
            "original_answer": answer,
            "correction": correction,
            "status": "pending_verification",
            "verification_source": None,
            "verification_note": None,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        self.data.append(record)
        self.save()

        return True

    def verify(self, index, is_correct, source=None, note=None):
        if not isinstance(index, int):
            return False

        if index < 0 or index >= len(self.data):
            return False

        record = self.data[index]

        if is_correct is True:
            record["status"] = "verified"
        elif is_correct is False:
            record["status"] = "rejected"
        else:
            return False

        record["verification_source"] = source
        record["verification_note"] = note
        record["verified_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        self.save()
        return True

    def get_all(self):
        return self.data

    def get_pending(self):
        return [
            item for item in self.data
            if item.get("status") == "pending_verification"
        ]

    def get_verified(self):
        return [
            item for item in self.data
            if item.get("status") == "verified"
        ]

    def get_rejected(self):
        return [
            item for item in self.data
            if item.get("status") == "rejected"
        ]


if __name__ == "__main__":
    feedback = LearnMindFeedback()

    print("LearnMind Feedback System Ready!")
    print("Total feedback:", len(feedback.get_all()))
    print("Pending:", len(feedback.get_pending()))
    print("Verified:", len(feedback.get_verified()))
    print("Rejected:", len(feedback.get_rejected()))
