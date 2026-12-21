
import json
import re
import unicodedata
from pathlib import Path
from difflib import SequenceMatcher
from collections import defaultdict

from memory import LearnMindMemory
from feedback import LearnMindFeedback


BASE_DIR = Path(__file__).resolve().parent

# একই প্রশ্নের বিভিন্ন রূপ
QUESTION_ALIASES = {
    "বাংলাদেশ কত সালে স্বাধীন হয়েছে": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশ কত সালে স্বাধীন হয়": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশের স্বাধীনতার বছর কত": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশের স্বাধীনতা কত সালে": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশ কবে স্বাধীন হয়েছে": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশ কবে স্বাধীন হয়": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",
    "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়েছিল": "বাংলাদেশের মুক্তিযুদ্ধ কত সালে হয়",

    "বাংলাদেশের সংবিধান কবে কার্যকর হয়": "বাংলাদেশের সংবিধান কবে কার্যকর হয়েছিল",
    "বাংলাদেশের সংবিধান কবে চালু হয়": "বাংলাদেশের সংবিধান কবে কার্যকর হয়েছিল",
    "বাংলাদেশের সংবিধান কোন তারিখে কার্যকর হয়": "বাংলাদেশের সংবিধান কবে কার্যকর হয়েছিল",
    "বাংলাদেশের সর্বোচ্চ আইন কবে কার্যকর হয়": "বাংলাদেশের সংবিধান কবে কার্যকর হয়েছিল",
    "বাংলাদেশের সংবিধান কবে থেকে চালু": "বাংলাদেশের সংবিধান কবে কার্যকর হয়েছিল",
}

# কাছাকাছি অর্থের শব্দ
SYNONYMS = {
    "স্বাধীন": {"মুক্ত", "স্বাধীনতা"},
    "কার্যকর": {"চালু", "প্রবর্তিত", "বলবৎ"},
    "চালু": {"কার্যকর", "প্রবর্তিত"},
    "শুরু": {"আরম্ভ", "সূচনা"},
    "শেষ": {"সমাপ্ত", "অবসান"},
    "কারণ": {"হেতু", "উপাদান"},
    "ফলাফল": {"পরিণতি", "ফল"},
    "পৃথিবী": {"বিশ্ব", "ধরিত্রী"},
    "মানুষ": {"ব্যক্তি", "মানব"},
}

STOP_WORDS = {
    "কবে", "কখন", "কত", "কোন", "কোনটি", "কি", "কী",
    "কেন", "কিভাবে", "কীভাবে", "হয়", "হয়", "হয়েছিল",
    "হয়েছিল", "হয়েছে", "হয়েছে", "ছিল", "আছে",
    "এর", "তে", "এ", "ও", "আর", "একটি", "এক",
    "বলুন", "জানাও", "জানতে", "চাই", "আমাকে",
    "অনুগ্রহ", "করে", "দয়া", "দয়া", "সম্পর্কে"
}


class LearnMindChat:

    def __init__(self):
        self.memory = LearnMindMemory()
        self.feedback = LearnMindFeedback()

        self.knowledge = {}
        self.ready = False

        self.load_knowledge()
        self.load_verified_knowledge()

    # বাংলা লেখা স্বাভাবিক করা
    def normalize(self, text):
        text = unicodedata.normalize("NFC", str(text))
        text = text.casefold()

        text = re.sub(r"[০-৯]", lambda m: str("০১২৩৪৫৬৭৮৯".index(m.group())), text)

        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # প্রশ্নের গুরুত্বপূর্ণ শব্দ বের করা
    def get_keywords(self, text):
        words = self.normalize(text).split()

        return {
            word for word in words
            if word not in STOP_WORDS and len(word) > 1
        }

    # সমার্থক শব্দের সম্প্রসারণ
    def expand_keywords(self, words):
        expanded = set(words)

        for word in words:
            expanded.update(SYNONYMS.get(word, set()))

            for original, synonyms in SYNONYMS.items():
                if word in synonyms:
                    expanded.add(original)

        return expanded

    # শব্দের মিল
    def keyword_similarity(self, text1, text2):
        words1 = self.expand_keywords(self.get_keywords(text1))
        words2 = self.expand_keywords(self.get_keywords(text2))

        if not words1 or not words2:
            return 0.0

        common = words1.intersection(words2)
        union = words1.union(words2)

        return len(common) / len(union)

    # অক্ষর ও বানানের মিল
    def character_similarity(self, text1, text2):
        return SequenceMatcher(
            None,
            self.normalize(text1),
            self.normalize(text2)
        ).ratio()

    # সামগ্রিক মিল নির্ণয়
    def calculate_similarity(self, question1, question2):
        word_score = self.keyword_similarity(
            question1, question2
        )

        char_score = self.character_similarity(
            question1, question2
        )

        return (word_score * 0.70) + (char_score * 0.30)

    # প্রশ্নের জ্ঞানভান্ডার লোড
    def load_knowledge(self):
        self.knowledge = {}

        filenames = [
            "data.json",
            "language_data.json"
        ]

        for filename in filenames:
            path = BASE_DIR / filename

            if not path.exists():
                continue

            try:
                with open(path, "r", encoding="utf-8") as file:
                    examples = json.load(file)

                if not isinstance(examples, list):
                    continue

                for item in examples:
                    if not isinstance(item, dict):
                        continue

                    question = item.get("question", "")
                    answer = item.get("answer", "")

                    if not isinstance(question, str):
                        continue

                    if not isinstance(answer, str):
                        continue

                    key = self.normalize(question)

                    if key and answer.strip():
                        self.knowledge[key] = answer.strip()

            except (json.JSONDecodeError, OSError) as error:
                print("Knowledge loading error:", filename, error)

        # Alias যুক্ত করা
        for alias, original in QUESTION_ALIASES.items():
            original_key = self.normalize(original)
            alias_key = self.normalize(alias)

            if original_key in self.knowledge:
                self.knowledge[alias_key] = self.knowledge[original_key]

        self.ready = bool(self.knowledge)

        print("Training Knowledge Loaded:", len(self.knowledge))

    # যাচাইকৃত জ্ঞান লোড
    def load_verified_knowledge(self):
        try:
            verified_items = self.memory.get_verified_knowledge()

            for item in verified_items:
                if not isinstance(item, dict):
                    continue

                question = item.get("question", "")
                answer = item.get("answer", "")

                if not question or not answer:
                    continue

                self.knowledge[self.normalize(question)] = str(answer)

                aliases = item.get("aliases", [])

                if isinstance(aliases, list):
                    for alias in aliases:
                        if isinstance(alias, str) and alias.strip():
                            self.knowledge[self.normalize(alias)] = str(answer)

            self.ready = bool(self.knowledge)

            print("Verified Knowledge Loaded:", len(verified_items))

        except Exception as error:
            print("Verified knowledge error:", error)

    # সরাসরি Alias খোঁজা
    def find_alias_answer(self, question):
        key = self.normalize(question)

        for alias, original in QUESTION_ALIASES.items():
            if key == self.normalize(alias):
                original_key = self.normalize(original)

                if original_key in self.knowledge:
                    return self.knowledge[original_key]

        return None

    # মূল উত্তর খোঁজার ইঞ্জিন
    def find_answer(self, question):
        key = self.normalize(question)

        if not key:
            return None

        # ১. হুবহু মিল
        if key in self.knowledge:
            return self.knowledge[key]

        # ২. Alias
        alias_answer = self.find_alias_answer(question)

        if alias_answer:
            return alias_answer

        # ৩. স্থায়ী জ্ঞানভান্ডার
        try:
            saved_answer = self.memory.find_knowledge(question)

            if saved_answer:
                return saved_answer

        except Exception as error:
            print("Memory search error:", error)

        # ৪. কাছাকাছি প্রশ্ন অনুসন্ধান
        candidates = []

        for saved_question, answer in self.knowledge.items():
            score = self.calculate_similarity(
                key,
                saved_question
            )

            candidates.append((score, answer, saved_question))

        candidates.sort(key=lambda item: item[0], reverse=True)

        if not candidates:
            return None

        best_score, best_answer, best_question = candidates[0]

        second_score = (
            candidates[1][0]
            if len(candidates) > 1
            else 0
        )

        # অস্পষ্ট মিল হলে উত্তর দেবে না
        if best_score < 0.76:
            return None

        if best_score < 0.90 and best_score - second_score < 0.05:
            return None

        return best_answer

    # ব্যবহারকারীর প্রশ্নের উত্তর
    def ask(self, question):
        question = str(question).strip()

        if not question:
            return "দয়া করে একটি প্রশ্ন লিখুন।"

        answer = self.find_answer(question)

        if answer:
            try:
                self.memory.add(question, answer)
            except Exception as error:
                print("Memory save error:", error)

            return answer

        return (
            "দুঃখিত, এই প্রশ্নের নির্ভরযোগ্য উত্তর "
            "এখনো আমার জ্ঞানভান্ডারে নেই। "
            "আমি ভুল তথ্য দিতে চাই না।"
        )

    # ব্যবহারকারীর সংশোধন গ্রহণ
    def add_feedback(self, question, answer, correction):
        return self.feedback.add(
            question,
            answer,
            correction
        )

    # সংশোধিত তথ্য যাচাই করে শেখা
    def verify_feedback(
        self,
        index,
        is_correct,
        source=None,
        note=None,
        aliases=None
    ):
        if not isinstance(index, int):
            return False

        records = self.feedback.get_all()

        if index < 0 or index >= len(records):
            return False

        record = records[index]

        if is_correct is not True:
            return self.feedback.verify(
                index,
                is_correct,
                source,
                note
            )

        if not source or not str(source).strip():
            return False

        saved = self.memory.add_knowledge(
            question=record["question"],
            answer=record["correction"],
            aliases=aliases,
            source=source,
            verified=True,
            verification_note=note
        )

        if not saved:
            return False

        self.feedback.verify(index, True, source, note)

        self.load_verified_knowledge()

        return True

    # জ্ঞানভান্ডারের পরিসংখ্যান
    def get_statistics(self):
        return {
            "total_knowledge": len(self.knowledge),
            "ready": self.ready,
            "total_aliases": len(QUESTION_ALIASES),
            "verified_knowledge": len(
                self.memory.get_verified_knowledge()
            )
        }

    # জ্ঞানভান্ডার পুনরায় লোড
    def refresh_knowledge(self):
        self.load_knowledge()
        self.load_verified_knowledge()

        return len(self.knowledge)


if __name__ == "__main__":

    ai = LearnMindChat()

    print("\nLearnMind AI Ready!")
    print("Knowledge:", len(ai.knowledge))
    print("Statistics:", ai.get_statistics())

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("LearnMind AI বন্ধ হয়েছে।")
            break

        print("\nLearnMind:", ai.ask(question))
