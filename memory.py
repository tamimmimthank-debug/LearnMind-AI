
import json
import re
import unicodedata
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent


class LearnMindMemory:

    def __init__(
        self,
        filename="memory_data.json",
        knowledge_filename="knowledge_data.json"
    ):
        self.filename = BASE_DIR / filename
        self.knowledge_filename = BASE_DIR / knowledge_filename

        self.data = self._read_json(self.filename, [])
        self.knowledge = self._read_json(
            self.knowledge_filename, []
        )

    def _read_json(self, path, default):
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as file:
                    return json.load(file)
        except (json.JSONDecodeError, OSError):
            pass
        return default

    def _save_json(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")

        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

        temp_path.replace(path)

    @staticmethod
    def normalize(text):
        text = unicodedata.normalize("NFKC", str(text))
        text = text.casefold()
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def load(self):
        self.data = self._read_json(self.filename, [])
        return self.data

    def save(self):
        self._save_json(self.filename, self.data)

    def add(self, user_message, ai_response, user_id="anonymous"):
        if not user_message or not ai_response:
            return False

        record = {
            "user_id": str(user_id),
            "question": str(user_message),
            "answer": str(ai_response),
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        self.data.append(record)

        # ইতিহাসের আকার সীমিত রাখা
        self.data = self.data[-500:]
        self.save()
        return True

    def get_history(self, limit=10, user_id=None):
        history = self.data

        if user_id is not None:
            history = [
                item for item in history
                if item.get("user_id") == str(user_id)
            ]

        return history[-max(1, min(int(limit), 100)):]

    def clear(self, user_id=None):
        if user_id is None:
            self.data = []
        else:
            self.data = [
                item for item in self.data
                if item.get("user_id") != str(user_id)
            ]

        self.save()
        return True

    def load_knowledge(self):
        self.knowledge = self._read_json(
            self.knowledge_filename, []
        )
        return self.knowledge

    def save_knowledge(self):
        self._save_json(
            self.knowledge_filename,
            self.knowledge
        )

    def add_knowledge(
        self,
        question,
        answer,
        aliases=None,
        source=None,
        verified=False,
        verification_note=None
    ):
        if verified is not True:
            return False

        if not question or not answer or not source:
            return False

        normalized = self.normalize(question)

        for item in self.knowledge:
            if self.normalize(item.get("question", "")) == normalized:
                item.update({
                    "answer": str(answer),
                    "aliases": aliases or [],
                    "source": str(source),
                    "verified": True,
                    "verification_note": verification_note or "",
                    "updated_at": datetime.now(timezone.utc).isoformat()
                })
                self.save_knowledge()
                return True

        self.knowledge.append({
            "question": str(question),
            "answer": str(answer),
            "aliases": aliases or [],
            "source": str(source),
            "verified": True,
            "verification_note": verification_note or "",
            "created_at": datetime.now(timezone.utc).isoformat()
        })

        self.save_knowledge()
        return True

    def get_verified_knowledge(self):
        self.load_knowledge()
        return [
            item for item in self.knowledge
            if item.get("verified") is True
        ]

    def find_knowledge(self, question):
        target = self.normalize(question)

        if not target:
            return None

        for item in self.get_verified_knowledge():
            candidates = [item.get("question", "")]
            candidates.extend(item.get("aliases", []))

            for candidate in candidates:
                if self.normalize(candidate) == target:
                    return item

        return None

    def get_knowledge_count(self):
        return len(self.get_verified_knowledge())
