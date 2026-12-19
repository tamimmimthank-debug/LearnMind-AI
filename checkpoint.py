
import torch
from pathlib import Path

class LearnMindCheckpoint:

    def __init__(self, folder="checkpoints"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, model, optimizer, epoch):
        path = self.folder / "latest.pth"

        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch
        }, path)

        print("Training checkpoint saved.")

    def load(self, model, optimizer):
        path = self.folder / "latest.pth"

        if not path.exists():
            return 0

        checkpoint = torch.load(path, map_location="cpu")

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])

        print("Training checkpoint loaded.")

        return checkpoint["epoch"]
