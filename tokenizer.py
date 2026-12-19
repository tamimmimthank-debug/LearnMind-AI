
import re
import json
import unicodedata
from pathlib import Path


class LearnMindTokenizer:

    def __init__(self):
        self.vocab = {
            "[PAD]": 0,
            "[UNK]": 1,
            "[START]": 2,
            "[END]": 3,
            "[SEP]": 4
        }
        self.reverse_vocab = {
            value: key for key, value in self.vocab.items()
        }

    def clean_text(self, text):
        text = unicodedata.normalize("NFC", str(text))
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def split_tokens(self, text):
        text = self.clean_text(text)
        return re.findall(
            r"[\u0980-\u09FF]+|[a-zA-Z0-9]+|[^\w\s]",
            text,
            flags=re.UNICODE
        )

    def train(self, texts):
        for text in texts:
            for token in self.split_tokens(text):
                if token not in self.vocab:
                    self.vocab[token] = len(self.vocab)

        self.update_reverse_vocab()

    def update_reverse_vocab(self):
        self.reverse_vocab = {
            int(value): key
            for key, value in self.vocab.items()
        }

    def encode(self, text):
        return [
            self.vocab.get(token, self.vocab["[UNK]"])
            for token in self.split_tokens(text)
        ]

    def decode(self, token_ids):
        tokens = []

        for token_id in token_ids:
            token = self.reverse_vocab.get(int(token_id), "[UNK]")

            if token in ("[PAD]", "[START]", "[END]", "[SEP]"):
                continue

            tokens.append(token)

        result = ""

        for token in tokens:
            if re.fullmatch(r"[\u0980-\u09FF]+", token):
                result += token
            elif re.fullmatch(r"[a-zA-Z0-9]+", token):
                if result and not result.endswith(" "):
                    result += " "
                result += token
            elif re.fullmatch(r"[^\w\s]", token):
                result += token
            else:
                if result and not result.endswith(" "):
                    result += " "
                result += token

        return self.clean_text(result)

    def save(self, filename="tokenizer.json"):
        Path(filename).write_text(
            json.dumps(self.vocab, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def load(self, filename="tokenizer.json"):
        self.vocab = json.loads(
            Path(filename).read_text(encoding="utf-8")
        )
        self.update_reverse_vocab()


if __name__ == "__main__":
    tokenizer = LearnMindTokenizer()

    samples = [
        "আমি LearnMind AI তৈরি করছি।",
        "তুমি কেমন আছো?",
        "আমার নাম LearnMind AI।",
        "আমি একটি কৃত্রিম বুদ্ধিমত্তা মডেল।"
    ]

    tokenizer.train(samples)

    original = "তুমি কেমন আছো?"
    encoded = tokenizer.encode(original)
    decoded = tokenizer.decode(encoded)

    print("Original:", original)
    print("Encoded:", encoded)
    print("Decoded:", decoded)

    tokenizer.save()
    print("LearnMind Tokenizer Ready!")
