
import torch
from pathlib import Path

class LearnMindCheckpoint:

    def __init__(self, folder="checkpoints"):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True)

    def save(self, model, optimizer, epoch, filename="latest.pth"):
        path = self.folder / filename

        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch
        }, path)

        print("Checkpoint saved:", path)

    def load(self, model, optimizer, filename="latest.pth"):
        path = self.folder / filename

        if not path.exists():
            print("No checkpoint found.")
            return 0

        checkpoint = torch.load(path, map_location="cpu")

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])

        print("Checkpoint loaded.")

        return checkpoint["epoch"]


if __name__ == "__main__":
    print("LearnMind Checkpoint System Ready!")
