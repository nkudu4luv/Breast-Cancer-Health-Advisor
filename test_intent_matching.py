import unittest
from pathlib import Path

from intent_matching import load_intents, match_intent


INTENT_PATH = Path(__file__).with_name("intent_base.json")


class IntentMatchingTests(unittest.TestCase):
    def test_all_requested_questions_match_without_model(self):
        intents = load_intents(INTENT_PATH)

        self.assertEqual(len(intents), 12)
        for intent in intents:
            with self.subTest(intent=intent["id"]):
                matched = match_intent(intent["question"], intents)
                self.assertIsNotNone(matched)
                self.assertEqual(matched["id"], intent["id"])

    def test_matching_ignores_case_and_punctuation(self):
        intents = load_intents(INTENT_PATH)

        matched = match_intent("  WHAT IS BRCA1!!! ", intents)

        self.assertIsNotNone(matched)
        self.assertEqual(matched["id"], "brca1")

    def test_curated_aliases_match_and_unknown_questions_do_not(self):
        intents = load_intents(INTENT_PATH)

        self.assertEqual(
            match_intent("Can a man get breast cancer?", intents)["id"],
            "male_breast_cancer",
        )
        self.assertIsNone(match_intent("Where can I find a clinic?", intents))
        self.assertIsNone(match_intent("   ", intents))


if __name__ == "__main__":
    unittest.main()
