
import torch
import torch.nn as nn
import torch.optim as optim

from model import LearnMindAI
from tokenizer import LearnMindTokenizer

# Training data
training_data = [
    ("হ্যালো", "হ্যালো! আমি LearnMind AI।"),
    ("তোমার নাম কি", "আমার নাম LearnMind AI।"),
    ("তুমি কি করতে পারো", "আমি প্রশ্নের উত্তর দিতে শিখছি।"),
    ("What is your name", "My name is LearnMind AI."),
    ("Hello", "Hello! I am LearnMind AI.")
]

# Create tokenizer
tokenizer = LearnMindTokenizer()

all_texts = []
for question, answer in training_data:
    all_texts.extend([question, answer])

tokenizer.train(all_texts)

# Prepare training sequences
sequences = []

for question, answer in training_data:
    ids = tokenizer.encode(question + " " + answer)
    if len(ids) >= 2:
        sequences.append(ids)

vocab_size = len(tokenizer.vocab)

model = LearnMindAI(vocab_size=vocab_size)

optimizer = optim.Adam(model.parameters(), lr=0.003)
criterion = nn.CrossEntropyLoss()

# Train model
for epoch in range(100):
    total_loss = 0

    for sequence in sequences:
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
            f"Epoch {epoch + 1}/100 | "
            f"Loss: {total_loss:.4f}"
        )

# Save model and tokenizer
torch.save(model.state_dict(), "learnmind_model.pth")
tokenizer.save("tokenizer.json")

print("LearnMind AI Training Complete!")
