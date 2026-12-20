
import json
import re
import unicodedata
from pathlib import Path

from memory import LearnMindMemory
from feedback import LearnMindFeedback


BASE_DIR = Path(__file__).resolve().parent


class LearnMindChat:

    def __init__(self):
        self.memory = LearnMindMemory()
        self.feedback = LearnMindFeedback()

        self.knowledge = {}
        self.ready = False

        self.load_knowledge()
        self.load_verified_knowledge()

    # -------------------------
    # Text Normalization
    # -------------------------

    def normalize(self, text):
        text = unicodedata.normalize("NFC", str(text))
        text = text.casefold()

        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # -------------------------
    # Load Training Knowledge
    # -------------------------

    def load_knowledge(self):
        self.knowledge = {}

        for filename in ["data.json", "language_data.json"]:
            path = BASE_DIR / filename

            if not path.exists():
                continue

            try:
                with open(path, "r", encoding="utf-8") as file:
                    examples = json.load(file)

                if not isinstance(examples, list):
                    continue

                for item in examples:
                    if not isinstance(item, dict):
                        continue

                    question = item.get("question", "")
                    answer = item.get("answer", "")

                    key = self.normalize(question)

                    if key and answer:
                        self.knowledge[key] = str(answer).strip()

            except (json.JSONDecodeError, OSError) as error:
                print("Knowledge loading error:", filename, error)

        self.ready = bool(self.knowledge)

        print("Training Knowledge Loaded:", len(self.knowledge))

    # -------------------------
    # Load Verified Knowledge
    # -------------------------

    def load_verified_knowledge(self):
        try:
            verified_items = self.memory.get_verified_knowledge()

            for item in verified_items:
                question = item.get("question", "")
                answer = item.get("answer", "")

                if not question or not answer:
                    continue

                self.knowledge[self.normalize(question)] = answer

                aliases = item.get("aliases", [])

                if isinstance(aliases, list):
                    for alias in aliases:
                        alias_key = self.normalize(alias)

                        if alias_key:
                            self.knowledge[alias_key] = answer

            self.ready = bool(self.knowledge)

            print("Verified Knowledge Loaded:", len(verified_items))

        except Exception as error:
            print("Verified knowledge error:", error)

    # -------------------------
    # Find Exact Answer
    # -------------------------

    def find_answer(self, question):
        key = self.normalize(question)

        if key in self.knowledge:
            return self.knowledge[key]

        saved_answer = self.memory.find_knowledge(question)

        if saved_answer:
            return saved_answer

        return None

    # -------------------------
    # Ask a Question
    # -------------------------

    def ask(self, question):
        question = str(question).strip()

        if not question:
            return "দয়া করে একটি প্রশ্ন লিখুন।"

        answer = self.find_answer(question)

        if answer:
            self.memory.add(question, answer)
            return answer

        answer = (
            "দুঃখিত, এই প্রশ্নের নির্ভরযোগ্য উত্তর "
            "এখনো আমার জানা নেই। আমি ভুল তথ্য দিতে চাই না।"
        )

        self.memory.add(question, answer)

        return answer

    # -------------------------
    # Save User Correction
    # -------------------------

    def add_feedback(self, question, answer, correction):
        return self.feedback.add(
            question,
            answer,
            correction
        )

    # -------------------------
    # Verify a Correction
    # -------------------------

    def verify_feedback(
        self,
        index,
        is_correct,
        source=None,
        note=None,
        aliases=None
    ):
        if not isinstance(index, int):
            return False

        records = self.feedback.get_all()

        if index < 0 or index >= len(records):
            return False

        record = records[index]

        if is_correct is not True:
            return self.feedback.verify(
                index,
                is_correct,
                source,
                note
            )

        if not source or not str(source).strip():
            return False

        saved = self.memory.add_knowledge(
            question=record["question"],
            answer=record["correction"],
            aliases=aliases,
            source=source,
            verified=True,
            verification_note=note
        )

        if not saved:
            return False

        self.feedback.verify(
            index,
            True,
            source,
            note
        )

        self.load_verified_knowledge()

        return True


if __name__ == "__main__":
    ai = LearnMindChat()

    print("LearnMind AI Ready!")
    print("Knowledge:", len(ai.knowledge))

    while True:
        question = input("You: ")

        if question.lower() == "exit":
            break

        print("LearnMind:", ai.ask(question))
