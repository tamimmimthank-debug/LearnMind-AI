
from dataset import LearnMindDataset
from feedback import LearnMindFeedback
from memory import LearnMindMemory

class LearnMindDashboard:

    def __init__(self):
        self.dataset = LearnMindDataset()
        self.feedback = LearnMindFeedback()
        self.memory = LearnMindMemory()

    def get_status(self):
        return {
            "AI": "LearnMind AI",
            "training_examples": self.dataset.count(),
            "feedback_count": len(self.feedback.get_all()),
            "saved_conversations": len(self.memory.data)
        }

    def show(self):
        status = self.get_status()

        print("=" * 40)
        print("       LEARNMIND AI DASHBOARD")
        print("=" * 40)

        for key, value in status.items():
            print(f"{key}: {value}")

        print("=" * 40)


if __name__ == "__main__":
    dashboard = LearnMindDashboard()
    dashboard.show()
