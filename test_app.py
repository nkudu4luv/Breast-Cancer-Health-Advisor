import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from medical_safety import mentions_possible_symptom


class AppBehaviorTests(unittest.TestCase):
    def test_safety_flags_breast_changes_and_common_symptom_variants(self):
        for question in (
            "I noticed a new breast change",
            "There is nipple discharge",
            "My skin is dimpling",
        ):
            with self.subTest(question=question):
                self.assertTrue(mentions_possible_symptom(question))

        self.assertFalse(mentions_possible_symptom("How does screening work?"))

    def test_local_faq_answers_without_an_openai_key(self):
        app_path = Path(__file__).with_name("app.py")
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            app = AppTest.from_file(str(app_path), default_timeout=30).run()
            app.chat_input[0].set_value("What is breast cancer?").run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any("abnormal cells in the breast" in item.value for item in app.markdown))
        self.assertTrue(any("without a model connection" in item.value for item in app.caption))
        self.assertEqual(app.session_state["messages"][-1]["source_mode"], "local_faq")
        self.assertEqual(len(app.link_button), 1)

    def test_risk_assessment_is_separate_and_recommends_care_for_symptoms(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertFalse(app.exception)

        app.segmented_control(key="active_view").set_value("Risk assessment").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.radio), 5)

        app.radio[0].set_value("Yes")
        app.radio[4].set_value("Yes")
        app.button(key="risk_assessment_submit").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["messages"]), 1)
        self.assertTrue(any("personal history" in item.value for item in app.markdown))
        self.assertTrue(any("cannot determine its cause" in item.value for item in app.error))


if __name__ == "__main__":
    unittest.main()
