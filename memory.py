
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
        self.filename = self._get_path(filename)
        self.knowledge_filename = self._get_path(
            knowledge_filename
        )

        self.data = []
        self.knowledge = []

        self.load()
        self.load_knowledge()

    def _get_path(self, filename):
        path = Path(filename)
        if not path.is_absolute():
            path = BASE_DIR / path
        return path

    def normalize(self, text):
        text = unicodedata.normalize("NFC", str(text))
        text = text.casefold()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _read_json(self, path, default):
        if not path.exists():
            return default

        try:
            with open(path, "r", encoding="utf-8") as file:
                result = json.load(file)

            return result

        except (json.JSONDecodeError, OSError) as error:
            print("Memory file reading error:", error)
            return default

    def _save_json(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = path.with_name(path.name + ".tmp")

        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )
            file.flush()

        temp_path.replace(path)

    # -------------------------
    # Conversation Memory
    # -------------------------

    def load(self):
        saved_data = self._read_json(self.filename, [])

        if isinstance(saved_data, list):
            self.data = saved_data
        else:
            self.data = []

    def add(self, user_message, ai_response):
        record = {
            "user": str(user_message),
            "assistant": str(ai_response),
            "time": datetime.now(timezone.utc).isoformat()
        }

        self.data.append(record)
        self.save()

    def save(self):
        self._save_json(self.filename, self.data)

    def get_history(self, limit=10):
        if limit <= 0:
            return []
        return self.data[-limit:]

    def clear(self):
        # Only conversation history is cleared.
        # Permanent knowledge is NOT deleted.
        self.data = []
        self.save()

    # -------------------------
    # Permanent Knowledge
    # -------------------------

    def load_knowledge(self):
        saved_data = self._read_json(
            self.knowledge_filename,
            []
        )

        if isinstance(saved_data, list):
            self.knowledge = saved_data
        else:
            self.knowledge = []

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
        # Unverified information is never saved
        # as permanent verified knowledge.
        if verified is not True:
            return False

        question = str(question).strip()
        answer = str(answer).strip()

        if not question or not answer:
            return False

        if aliases is None:
            aliases = []

        if not isinstance(aliases, list):
            aliases = [aliases]

        clean_aliases = []

        for alias in aliases:
            alias = str(alias).strip()
            if alias and alias not in clean_aliases:
                clean_aliases.append(alias)

        record = {
            "question": question,
            "normalized_question": self.normalize(question),
            "answer": answer,
            "aliases": clean_aliases,
            "source": source,
            "verification_note": verification_note,
            "verified": True,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        normalized_question = self.normalize(question)

        # Update an existing matching fact.
        for index, old_record in enumerate(self.knowledge):
            old_question = self.normalize(
                old_record.get("question", "")
            )

            if old_question == normalized_question:
                self.knowledge[index] = record
                self.save_knowledge()
                return True

        self.knowledge.append(record)
        self.save_knowledge()

        return True

    def get_verified_knowledge(self):
        return [
            item for item in self.knowledge
            if item.get("verified") is True
        ]

    def find_knowledge(self, question):
        key = self.normalize(question)

        if not key:
            return None

        for item in self.get_verified_knowledge():

            saved_question = self.normalize(
                item.get("question", "")
            )

            if key == saved_question:
                return item.get("answer")

            aliases = item.get("aliases", [])

            for alias in aliases:
                if key == self.normalize(alias):
                    return item.get("answer")

        return None

    def get_knowledge_count(self):
        return len(self.get_verified_knowledge())


if __name__ == "__main__":
    memory = LearnMindMemory()

    print("LearnMind Memory System Ready!")
    print("Saved conversations:", len(memory.data))
    print("Verified knowledge:", memory.get_knowledge_count())
