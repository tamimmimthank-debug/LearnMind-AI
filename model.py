
import torch
import torch.nn as nn

class LearnMindAI(nn.Module):
    def __init__(self, vocab_size, embedding_size=128):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_size
        )

        self.lstm = nn.LSTM(
            embedding_size,
            embedding_size,
            batch_first=True
        )

        self.output = nn.Linear(
            embedding_size, vocab_size
        )

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        hidden, _ = self.lstm(embedded)
        return self.output(hidden)


if __name__ == "__main__":
    model = LearnMindAI(vocab_size=1000)

    sample = torch.randint(0, 1000, (1, 10))

    result = model(sample)

    print("LearnMind AI Model Ready!")
    print("Output shape:", result.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
