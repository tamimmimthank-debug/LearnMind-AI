import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from memory import LearnMindMemory
from feedback import LearnMindFeedback

BASE_DIR = Path(__file__).resolve().parent

QUESTION_ALIASES = {
    "বাংলাদেশ কত সালে স্বাধীন হয়েছে": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশ কত সালে স্বাধীন হয়": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশের স্বাধীনতার বছর কত": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশের স্বাধীনতা কত সালে": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশ কবে স্বাধীন হয়েছে": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশ কবে স্বাধীন হয়": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়েছিল": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়েছিল": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশ ১৯৭১": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "১৯৭১ সালে কোন দেশ স্বাধীন হয়েছিল": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
}


class LearnMindChat:

    def __init__(self):
        self.memory = LearnMindMemory()
        self.feedback = LearnMindFeedback()
        self.knowledge = {}
        self.ready = False

        self.load_knowledge()
        self.load_verified_knowledge()

    def normalize(self, text):
        text = unicodedata.normalize("NFC", str(text))
        text = text.casefold()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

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

        for alias, original_question in QUESTION_ALIASES.items():
            original_key = self.normalize(original_question)
            alias_key = self.normalize(alias)

            if original_key in self.knowledge and alias_key:
                self.knowledge[alias_key] = self.knowledge[original_key]

        self.ready = bool(self.knowledge)
        print("Training Knowledge Loaded:", len(self.knowledge))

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

    def find_answer(self, question):
        key = self.normalize(question)

        if key in self.knowledge:
            return self.knowledge[key]

        saved_answer = self.memory.find_knowledge(question)

        if saved_answer:
            return saved_answer

        best_score = 0
        best_answer = None

        for saved_question, answer in self.knowledge.items():
            score = SequenceMatcher(
                None,
                key,
                saved_question
            ).ratio()

            if score > best_score:
                best_score = score
                best_answer = answer

        if best_score >= 0.88:
            return best_answer

        return None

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

    def add_feedback(self, question, answer, correction):
        return self.feedback.add(question, answer, correction)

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

        self.feedback.verify(index, True, source, note)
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

