
import json
import random
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path

from model import LearnMindAI
from tokenizer import LearnMindTokenizer


DATA_FILES = ["data.json", "language_data.json"]
MODEL_FILE = Path("learnmind_model.pth")
TOKENIZER_FILE = Path("tokenizer.json")

EPOCHS = 100
LEARNING_RATE = 0.001


def load_data():
    examples = []

    for filename in DATA_FILES:
        path = Path(filename)

        if not path.exists():
            continue

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list):
            raise ValueError(f"{filename} must contain a JSON list.")

        for item in data:
            if (
                isinstance(item, dict)
                and isinstance(item.get("question"), str)
                and isinstance(item.get("answer"), str)
                and item["question"].strip()
                and item["answer"].strip()
            ):
                examples.append(item)

    return examples


def train():
    torch.manual_seed(42)
    random.seed(42)

    examples = load_data()

    if not examples:
        raise ValueError("Training data পাওয়া যায়নি।")

    print("Training examples:", len(examples))

    tokenizer = LearnMindTokenizer()

    texts = []

    for item in examples:
        texts.append(item["question"])
        texts.append(item["answer"])

    tokenizer.train(texts)
    tokenizer.save(str(TOKENIZER_FILE))

    vocab_size = len(tokenizer.vocab)

    model = LearnMindAI(vocab_size=vocab_size)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss(reduction="none")

    model.train()

    for epoch in range(EPOCHS):
        random.shuffle(examples)
        total_loss = 0.0
        trained_examples = 0

        for item in examples:
            question_tokens = tokenizer.encode(
                item["question"]
            )

            answer_tokens = tokenizer.encode(
                item["answer"]
            )

            if not question_tokens or not answer_tokens:
                continue

            sequence = (
                question_tokens
                + [tokenizer.vocab["[SEP]"]]
                + answer_tokens
                + [tokenizer.vocab["[END]"]]
            )

            inputs = torch.tensor(
                [sequence[:-1]],
                dtype=torch.long
            )

            targets = torch.tensor(
                [sequence[1:]],
                dtype=torch.long
            )

            optimizer.zero_grad()

            outputs = model(inputs)

            losses = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            answer_start = len(question_tokens)

            answer_losses = losses[answer_start:]

            if answer_losses.numel() == 0:
                continue

            loss = answer_losses.mean()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()
            trained_examples += 1

        if (epoch + 1) % 10 == 0:
            average_loss = total_loss / max(
                trained_examples, 1
            )

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"Loss: {average_loss:.4f}"
            )

    torch.save(model.state_dict(), MODEL_FILE)

    print("LearnMind AI training complete!")
    print("Vocabulary size:", vocab_size)
    print("Model and tokenizer saved successfully.")


if __name__ == "__main__":
    train()
