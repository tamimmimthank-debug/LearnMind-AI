
import re
import json
from pathlib import Path

class LearnMindTokenizer:
    def __init__(self):
        self.vocab = {
            "[PAD]": 0,
            "[UNK]": 1,
            "[START]": 2,
            "[END]": 3
        }
        self.reverse_vocab = {
            value: key for key, value in self.vocab.items()
        }

    def train(self, texts):
        for text in texts:
            for token in re.findall(r"\w+|[^\w\s]", text.lower()):
                if token not in self.vocab:
                    index = len(self.vocab)
                    self.vocab[token] = index
                    self.reverse_vocab[index] = token

    def encode(self, text):
        tokens = re.findall(r"\w+|[^\w\s]", text.lower())
        return [
            self.vocab.get(token, self.vocab["[UNK]"])
            for token in tokens
        ]

    def decode(self, token_ids):
        tokens = [
            self.reverse_vocab.get(i, "[UNK]")
            for i in token_ids
        ]
        return " ".join(tokens)

    def save(self, filename="tokenizer.json"):
        Path(filename).write_text(
            json.dumps(self.vocab, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def load(self, filename="tokenizer.json"):
        self.vocab = json.loads(
            Path(filename).read_text(encoding="utf-8")
        )
        self.reverse_vocab = {
            value: key for key, value in self.vocab.items()
        }


if __name__ == "__main__":
    tokenizer = LearnMindTokenizer()
    tokenizer.train([
        "আমি LearnMind AI তৈরি করছি",
        "I am building my own AI"
    ])

    print("LearnMind Tokenizer Ready!")
    print(tokenizer.encode("আমি নিজের AI তৈরি করছি"))
