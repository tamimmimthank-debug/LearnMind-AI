
from chat import LearnMindChat

def main():
    print("=" * 40)
    print("       LearnMind AI Test")
    print("=" * 40)

    ai = LearnMindChat()

    if not ai.ready:
        print("AI model is not ready.")
        print("Run train.py first.")
        return

    questions = [
        "হ্যালো",
        "তোমার নাম কী?",
        "বাংলাদেশের রাজধানী কী?",
        "Hello"
    ]

    for question in questions:
        print("\nQuestion:", question)
        print("Answer:", ai.ask(question))

    print("\nLearnMind AI Test Finished!")

if __name__ == "__main__":
    main()
