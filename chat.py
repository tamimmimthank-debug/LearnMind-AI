
import torch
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

        except (FileNotFoundError, RuntimeError, ValueError):
            print("LearnMind model is not trained yet.")

    def ask(self, question):
        if not self.ready:
            return "আমার মডেল এখনো প্রশিক্ষিত হয়নি।"

        tokens = self.tokenizer.encode(question)

        if not tokens:
            return "দয়া করে একটি প্রশ্ন লিখুন।"

        generated = tokens[:]

        with torch.no_grad():
            for _ in range(40):
                inputs = torch.tensor([generated])
                outputs = self.model(inputs)

                next_token = outputs[0, -1].argmax().item()

                if next_token == self.tokenizer.vocab["[END]"]:
                    break

                generated.append(next_token)

        answer_tokens = generated[len(tokens):]
        answer = self.tokenizer.decode(answer_tokens)

        if not answer.strip():
            answer = "আমি এখনো এই প্রশ্নের উত্তর শিখিনি।"

        self.memory.add(question, answer)
        return answer

    def add_feedback(self, question, answer, correction):
        self.feedback.add(question, answer, correction)
