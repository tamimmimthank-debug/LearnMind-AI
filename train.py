
import json
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from model import LearnMindAI
from tokenizer import LearnMindTokenizer

DATA_FILE = Path("data.json")
LANGUAGE_FILE = Path("language_data.json")
MODEL_FILE = Path("learnmind_model.pth")
TOKENIZER_FILE = Path("tokenizer.json")

def load_data():
    examples = []

    for filename in [DATA_FILE, LANGUAGE_FILE]:
        if filename.exists():
            with open(filename, "r", encoding="utf-8") as file:
                data = json.load(file)
                examples.extend(data)

    return examples

def train():
    examples = load_data()

    if not examples:
        print("Training data পাওয়া যায়নি।")
        return

    tokenizer = LearnMindTokenizer()
    texts = []

    for item in examples:
        texts.extend([item["question"], item["answer"]])

    tokenizer.train(texts)
    tokenizer.save(str(TOKENIZER_FILE))

    vocab_size = len(tokenizer.vocab)
    model = LearnMindAI(vocab_size=vocab_size)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(100):
        total_loss = 0

        for item in examples:
            sequence = (
                tokenizer.encode(item["question"])
                + [tokenizer.vocab["[END]"]]
                + tokenizer.encode(item["answer"])
                + [tokenizer.vocab["[END]"]]
            )

            if len(sequence) < 2:
                continue

            inputs = torch.tensor([sequence[:-1]])
            targets = torch.tensor([sequence[1:]])

            optimizer.zero_grad()
            outputs = model(inputs)

            loss = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/100 "
                f"Loss: {total_loss:.4f}"
            )

    torch.save(model.state_dict(), MODEL_FILE)
    print("LearnMind AI training complete!")

if __name__ == "__main__":
    train()
