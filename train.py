
import torch
import torch.nn as nn
import torch.optim as optim

from model import LearnMindAI
from tokenizer import LearnMindTokenizer
from dataset import LearnMindDataset
from checkpoint import LearnMindCheckpoint

def train():
    dataset = LearnMindDataset()
    tokenizer = LearnMindTokenizer()

    examples = dataset.get_all()

    if not examples:
        print("No training data found.")
        return

    texts = []
    for item in examples:
        texts.append(item["question"])
        texts.append(item["answer"])

    tokenizer.train(texts)
    tokenizer.save()

    vocab_size = len(tokenizer.vocab)

    model = LearnMindAI(vocab_size=vocab_size)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    checkpoint = LearnMindCheckpoint()

    start_epoch = checkpoint.load(model, optimizer)

    model.train()

    for epoch in range(start_epoch, 100):
        total_loss = 0

        for item in examples:
            sequence = tokenizer.encode(
                item["question"] + " " + item["answer"]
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
                f"Epoch {epoch + 1}: "
                f"Loss {total_loss:.4f}"
            )

            checkpoint.save(
                model,
                optimizer,
                epoch + 1
            )

    torch.save(model.state_dict(), "learnmind_model.pth")

    print("LearnMind training completed!")

if __name__ == "__main__":
    train()
