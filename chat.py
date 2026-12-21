
import json
from pathlib import Path
from difflib import SequenceMatcher

from memory import LearnMindMemory
from feedback import LearnMindFeedback
from learning import save_experience, find_knowledge


BASE_DIR = Path(__file__).resolve().parent


class LearnMindChat:

    def __init__(self):
        self.memory = LearnMindMemory()
        self.feedback = LearnMindFeedback()
        self.data = self.load_data()

        # Engine চালু থাকলে ready True থাকবে
        self.ready = True

    def load_data(self):
        file_path = BASE_DIR / "data.json"

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, list):
                return data

            if isinstance(data, dict):
                if isinstance(data.get("questions"), list):
                    return data["questions"]
                return [data]

        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass

        return []

    @staticmethod
    def normalize(text):
        return " ".join(str(text).casefold().strip().split())

    def search_database(self, question):
        target = self.normalize(question)

        if not target:
            return None

        best_answer = None
        best_score = 0

        for item in self.data:
            if not isinstance(item, dict):
                continue

            saved_question = item.get("question", "")
            answer = item.get("answer", "")

            if not saved_question or not answer:
                continue

            candidates = [saved_question]
            aliases = item.get("aliases", [])

            if isinstance(aliases, list):
                candidates.extend(aliases)

            for candidate in candidates:
                candidate = self.normalize(candidate)

                if candidate == target:
                    return answer

                score = SequenceMatcher(
                    None, target, candidate
                ).ratio()

                if score > best_score:
                    best_score = score
                    best_answer = answer

        if best_score >= 0.86:
            return best_answer

        return None

    def search_knowledge(self, question):
        # প্রথমে JSON memory
        result = self.memory.find_knowledge(question)

        if result:
            return result.get("answer")

        # এরপর SQLite knowledge
        result = find_knowledge(question)

        if result:
            return result.get("answer")

        return None

    def ask(self, message, user_id="anonymous"):
        if not isinstance(message, str) or not message.strip():
            return "দয়া করে একটি প্রশ্ন লিখুন।"

        question = message.strip()

        # ১. যাচাইকৃত জ্ঞান খোঁজা
        answer = self.search_knowledge(question)

        # ২. মূল প্রশ্ন-উত্তর ডেটাবেস খোঁজা
        if not answer:
            answer = self.search_database(question)

        # ৩. উত্তর না পেলে
        if not answer:
            answer = (
                "দুঃখিত! এই প্রশ্নের নির্ভরযোগ্য উত্তর "
                "এখনো আমার জ্ঞানভান্ডারে নেই। "
                "তুমি সঠিক উত্তর জানলে সংশোধন হিসেবে জমা দিতে পারো।"
            )

        # কথোপকথন সংরক্ষণ
        self.memory.add(question, answer, user_id=user_id)

        # SQLite-এ শেখার অভিজ্ঞতা সংরক্ষণ
        try:
            save_experience(user_id, question, answer)
        except Exception:
            pass

        return answer

    def add_feedback(
        self,
        question,
        answer,
        correction,
        user_id="anonymous"
    ):
        return self.feedback.add(
            question,
            answer,
            correction,
            user_id=user_id
        )

    def verify_feedback(
        self,
        feedback_id,
        is_correct,
        source=None,
        note=None
    ):
        record = next(
            (
                item for item in self.feedback.get_all()
                if item.get("id") == feedback_id
            ),
            None
        )

        if not record:
            return False

        if is_correct and not source:
            return False

        success = self.feedback.verify(
            feedback_id,
            is_correct,
            source=source,
            note=note
        )

        if not success:
            return False

        if is_correct:
            return self.memory.add_knowledge(
                question=record["question"],
                answer=record["correction"],
                source=source,
                verified=True,
                verification_note=note
            )

        return True

    def get_pending_feedback(self):
        return self.feedback.get_pending()

    def get_statistics(self):
        return {
            "knowledge_count": self.memory.get_knowledge_count(),
            "feedback": self.feedback.statistics()
        }
