
import json
from pathlib import Path
from datetime import datetime, timezone

class LearnMindFeedback:

    def __init__(self, filename="feedback_data.json"):
        self.filename = Path(filename)
        self.data = []
        self.load()

    def load(self):
        if self.filename.exists():
            with open(self.filename, "r", encoding="utf-8") as file:
                self.data = json.load(file)

    def add(self, question, answer, correction):
        record = {
            "question": question,
            "answer": answer,
            "correction": correction,
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        self.data.append(record)
        self.save()

    def save(self):
        with open(self.filename, "w", encoding="utf-8") as file:
            json.dump(
                self.data,
                file,
                ensure_ascii=False,
                indent=2
            )

    def get_all(self):
        return self.data


if __name__ == "__main__":
    feedback = LearnMindFeedback()
    print("LearnMind Feedback System Ready!")
    print("Total feedback:", len(feedback.get_all()))
