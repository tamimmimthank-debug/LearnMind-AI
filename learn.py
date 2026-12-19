
from dataset import LearnMindDataset
from feedback import LearnMindFeedback

class LearnMindLearning:

    def __init__(self):
        self.dataset = LearnMindDataset()
        self.feedback = LearnMindFeedback()

    def add_knowledge(self, question, answer):
        if not question.strip() or not answer.strip():
            return "Question and answer cannot be empty."

        self.dataset.add(question.strip(), answer.strip())
        return "New knowledge saved!"

    def review_feedback(self):
        return self.feedback.get_all()

    def approve_feedback(self, index):
        records = self.feedback.get_all()

        if index < 0 or index >= len(records):
            return "Invalid feedback number."

        item = records[index]

        if not item.get("correction", "").strip():
            return "Correction is empty."

        self.dataset.add(
            item["question"],
            item["correction"]
        )

        return "Approved knowledge added to training data."

    def get_knowledge_count(self):
        return self.dataset.count()


if __name__ == "__main__":
    learning = LearnMindLearning()
    print("LearnMind Learning System Ready!")
    print("Training examples:", learning.get_knowledge_count())
