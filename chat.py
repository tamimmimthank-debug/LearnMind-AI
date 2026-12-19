
import json
import re
import unicodedata
from pathlib import Path

from memory import LearnMindMemory
from feedback import LearnMindFeedback


class LearnMindChat:
    def __init__(self):
        self.memory = LearnMindMemory()
        self.feedback = LearnMindFeedback()
        self.knowledge = {}
        self.ready = False

        self.load_knowledge()

    def normalize(self, text):
        text = unicodedata.normalize("NFC", str(text))
        text = text.casefold()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def load_knowledge(self):
        self.knowledge = {}

        for filename in ["data.json", "language_data.json"]:
            path = Path(filename)

            if not path.exists():
                continue

            try:
                with open(path, "r", encoding="utf-8") as file:
                    examples = json.load(file)

                for item in examples:
                    question = item.get("question", "")
                    answer = item.get("answer", "")

                    key = self.normalize(question)

                    if key and answer:
                        self.knowledge[key] = answer

            except (json.JSONDecodeError, OSError) as error:
                print(f"Knowledge loading error: {filename}", error)

        self.ready = bool(self.knowledge)

        print("LearnMind Knowledge Loaded:", len(self.knowledge))

    def ask(self, question):
        if not str(question).strip():
            return "দয়া করে একটি প্রশ্ন লিখুন।"

        key = self.normalize(question)

        if key in self.knowledge:
            answer = self.knowledge[key]
        else:
            answer = "দুঃখিত, এই প্রশ্নের নির্ভরযোগ্য উত্তর এখনো আমার জানা নেই।"

        self.memory.add(question, answer)
        return answer

    def add_feedback(self, question, answer, correction):
        self.feedback.add(question, answer, correction)
