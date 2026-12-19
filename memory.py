
import json
from pathlib import Path
from datetime import datetime, timezone

class LearnMindMemory:

    def __init__(self, filename="memory_data.json"):
        self.filename = Path(filename)
        self.data = []
        self.load()

    def load(self):
        if self.filename.exists():
            try:
                with open(self.filename, "r", encoding="utf-8") as file:
                    self.data = json.load(file)
            except (json.JSONDecodeError, OSError):
                self.data = []

    def add(self, user_message, ai_response):
        record = {
            "user": user_message,
            "assistant": ai_response,
            "time": datetime.now(timezone.utc).isoformat()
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

    def get_history(self, limit=10):
        return self.data[-limit:]

    def clear(self):
        self.data = []
        self.save()


if __name__ == "__main__":
    memory = LearnMindMemory()
    print("LearnMind Memory System Ready!")
    print("Saved conversations:", len(memory.data))
