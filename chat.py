
import torch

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
            return "LearnMind AI এখনো প্রশিক্ষিত হয়নি।"

        tokens = self.tokenizer.encode(question)

        if not tokens:
            return "একটি প্রশ্ন লিখুন।"

        input_ids = torch.tensor([tokens])

        with torch.no_grad():
            output = self.model(input_ids)

        predicted_ids = output.argmax(dim=-1)[0].tolist()
        answer = self.tokenizer.decode(predicted_ids)

        self.memory.add(question, answer)

        return answer

    def add_feedback(self, question, answer, correction):
        self.feedback.add(question, answer, correction)
        return "Feedback saved successfully!"


if __name__ == "__main__":
    ai = LearnMindChat()
    print("LearnMind AI Chat System Ready!")
