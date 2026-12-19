import json
import re
import unicodedata
import torch
from pathlib import Path

from memory import LearnMindMemory
from feedback import LearnMindFeedback
from model import LearnMindAI
from tokenizer import LearnMindTokenizer

BASE_DIR = Path(__file__).resolve().parent


class LearnMindChat:
    def __init__(self):
        self.memory = LearnMindMemory()
        self.feedback = LearnMindFeedback()
        self.knowledge = {}
        self.ready = False
        self.tokenizer = None
        self.model = None
        self.model_ready = False
        self.load_knowledge()
        self.load_model()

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

    def load_model(self):
        tokenizer_path = BASE_DIR / "tokenizer.json"
        model_path = BASE_DIR / "learnmind_model.pth"
        try:
            if not tokenizer_path.exists() or not model_path.exists():
                print("LearnMind trained model files missing.")
                return
            self.tokenizer = LearnMindTokenizer()
            self.tokenizer.load(str(tokenizer_path))
            self.model = LearnMindAI(vocab_size=len(self.tokenizer.vocab))
            state_dict = torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.model_ready = True
            print("LearnMind LSTM Model Loaded Successfully!")
        except Exception as error:
            self.model = None
            self.tokenizer = None
            self.model_ready = False
            print("LearnMind Model Loading Error:", error)

    def generate_answer(self, question):
        if not self.model_ready:
            return None
        try:
            input_tokens = self.tokenizer.encode(question)
            input_tokens.append(self.tokenizer.vocab["[SEP]"])
            input_ids = torch.tensor([input_tokens], dtype=torch.long)
            generated_tokens = []
            with torch.no_grad():
                for _ in range(100):
                    outputs = self.model(input_ids)
                    next_token = int(torch.argmax(outputs[0, -1, :]).item())
                    if next_token in (
                        self.tokenizer.vocab["[END]"],
                        self.tokenizer.vocab["[SEP]"],
                        self.tokenizer.vocab["[PAD]"]
                    ):
                        break
                    generated_tokens.append(next_token)
                    next_tensor = torch.tensor([[next_token]], dtype=torch.long)
                    input_ids = torch.cat([input_ids, next_tensor], dim=1)
            answer = self.tokenizer.decode(generated_tokens)
            return answer.strip() if answer.strip() else None
        except Exception as error:
            print("Answer generation error:", error)
            return None

    def ask(self, question):
        if not str(question).strip():
            return "দয়া করে একটি প্রশ্ন লিখুন।"
        key = self.normalize(question)
        if key in self.knowledge:
            answer = self.knowledge[key]
        else:
            generated_answer = self.generate_answer(question)
            answer = generated_answer or (
                "দুঃখিত, এই প্রশ্নের নির্ভরযোগ্য উত্তর "
                "এখনো আমার জানা নেই।"
            )
        self.memory.add(question, answer)
        return answer

    def add_feedback(self, question, answer, correction):
        self.feedback.add(question, answer, correction)
