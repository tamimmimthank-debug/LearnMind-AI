
import torch

from model import LearnMindAI
from tokenizer import LearnMindTokenizer


class LearnMindChat:

    def __init__(self):
        self.tokenizer = LearnMindTokenizer()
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

            print("LearnMind AI Model Loaded!")

        except (FileNotFoundError, RuntimeError, ValueError):
            print("LearnMind model is not trained yet.")

    def ask(self, question):
        if not self.ready:
            return "আমার AI মডেল এখনো প্রশিক্ষিত হয়নি।"

        tokens = self.tokenizer.encode(question)

        if not tokens:
            return "একটি প্রশ্ন লিখুন।"

        input_ids = torch.tensor([tokens])

        with torch.no_grad():
            output = self.model(input_ids)

        predicted_ids = output.argmax(dim=-1)[0].tolist()

        return self.tokenizer.decode(predicted_ids)


if __name__ == "__main__":
    ai = LearnMindChat()

    while True:
        question = input("You: ")

        if question.lower() in ["exit", "quit"]:
            break

        print("LearnMind:", ai.ask(question))
