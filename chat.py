
import torch
import json
import re
import unicodedata
from pathlib import Path

from model import LearnMindAI
from tokenizer import LearnMindTokenizer
from memory import LearnMindMemory
from feedback import LearnMindFeedback


class LearnMindChat:
    def __init__(self):
        self.tokenizer = LearnMindTokenizer()
        self.memory = LearnMindMemory()
        self.feedback = LearnMindFeedback()

        self.model = None
        self.ready = False
        self.knowledge = {}

        self.load_knowledge()

        try:
            self.tokenizer.load("tokenizer.json")

            self.model = LearnMindAI(
                vocab_size=len(self.tokenizer.vocab)
            )

            self.model.load_state_dict(
                torch.load(
                    "learnmind_model.pth",
                    map_location="cpu"
                )
            )

            self.model.eval()
            self.ready = True

            print("LearnMind AI Model Ready!")

        except (FileNotFoundError, RuntimeError, ValueError, OSError):
            print("LearnMind model is not trained yet.")

    def normalize(self, text):
        text = unicodedata.normalize("NFC", str(text))
        text = text.casefold()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def load_knowledge(self):
        files = ["data.json", "language_data.json"]

        for filename in files:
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

        print(
            "LearnMind Knowledge Loaded:",
            len(self.knowledge)
        )

    def ask(self, question):
        if not str(question).strip():
            return "দয়া করে একটি প্রশ্ন লিখুন।"

        # প্রথমে পরিচিত প্রশ্ন খুঁজবে
        key = self.normalize(question)

        if key in self.knowledge:
            answer = self.knowledge[key]
            self.memory.add(question, answer)
            return answer

        # পরিচিত প্রশ্ন না হলে AI মডেল ব্যবহার করবে
        if not self.ready:
            return "আমি এখনো এই প্রশ্নের উত্তর শিখিনি।"

        tokens = self.tokenizer.encode(question)

        if not tokens:
            return "দয়া করে একটি প্রশ্ন লিখুন।"

        generated = tokens + [
            self.tokenizer.vocab["[SEP]"]
        ]

        with torch.no_grad():
            for _ in range(40):
                inputs = torch.tensor(
                    [generated],
                    dtype=torch.long
                )

                outputs = self.model(inputs)

                next_token = outputs[0, -1].argmax().item()

                if next_token == self.tokenizer.vocab["[END]"]:
                    break

                generated.append(next_token)

        answer_tokens = generated[len(tokens) + 1:]
        answer = self.tokenizer.decode(answer_tokens)

        if not answer.strip():
            answer = "আমি এখনো এই প্রশ্নের উত্তর শিখিনি।"

        self.memory.add(question, answer)
        return answer

    def add_feedback(self, question, answer, correction):
        self.feedback.add(question, answer, correction)
