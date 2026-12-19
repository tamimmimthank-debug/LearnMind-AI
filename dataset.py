
import json
from pathlib import Path

class LearnMindDataset:
    def __init__(self, filename="data.json"):
        self.filename = Path(filename)
        self.data = []
        self.load()

    def load(self):
        if not self.filename.exists():
            self.data = []
            return

        with open(self.filename, "r", encoding="utf-8") as file:
            self.data = json.load(file)

    def add(self, question, answer):
        self.data.append({
            "question": question,
            "answer": answer
        })
        self.save()

    def save(self):
        with open(self.filename, "w", encoding="utf-8") as file:
            json.dump(
                self.data,
                file,
                ensure_ascii=False,
                indent=2
            )

    def get_all(self):
        return self.data

    def count(self):
        return len(self.data)


if __name__ == "__main__":
    dataset = LearnMindDataset()

    print("LearnMind Dataset Ready!")
    print("Total training examples:", dataset.count())
