
import unittest

from langchain_core.messages import HumanMessage
from agent.graph import agent


def get_answer(result):
    """Extract readable text from the agent's final response."""
    content = result["messages"][-1].content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return " ".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    return str(content)


class TestGeminiAgent(unittest.TestCase):

    def ask_agent(self, messages):
        """Invoke Gemini and handle API quota errors."""
        try:
            result = agent.invoke({"messages": messages})

        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                self.skipTest("Gemini API quota exceeded")
            raise

        answer = get_answer(result)
        print("\nAGENT RESPONSE:\n", answer)

        return result, answer.lower()

    # 1. Clinical history summarization
    def test_clinical_history_summary(self):
        _, answer = self.ask_agent([
            HumanMessage(content=(
                "The patient ID is DEMO001. "
                "Summarize the patient's documented symptoms "
                "and how they changed over time. "
                "Use the clinical notes."
            ))
        ])

        self.assertIn("palpitation", answer)

        self.assertTrue(
            "2026-10-20" in answer
            or "october 20, 2026" in answer
        )

        self.assertTrue(
            "frequent" in answer or "less" in answer
        )

    # 2. ECG history retrieval
    def test_ecg_history_summary(self):
        _, answer = self.ask_agent([
            HumanMessage(content=(
                "The patient ID is 302. "
                "Summarize the two ECG records, including "
                "their recording dates and main superclass predictions."
            ))
        ])

        self.assertTrue(
            "1989-02-22" in answer
            or "february 22, 1989" in answer
        )

        self.assertTrue(
            "1989-02-23" in answer
            or "february 23, 1989" in answer
        )

        self.assertIn("sttc", answer)
        self.assertIn("hyp", answer)

    # 3. ECG comparison
    def test_ecg_comparison(self):
        _, answer = self.ask_agent([
            HumanMessage(content=(
                "The patient ID is 302. "
                "Compare the two most recent ECG records. "
                "Explain which superclass probabilities "
                "increased or decreased, using percentage points."
            ))
        ])

        self.assertIn("40.52", answer)
        self.assertIn("mi", answer)
        self.assertIn("34.29", answer)
        self.assertIn("hyp", answer)
        self.assertIn("percentage point", answer)

    # 4. Follow-up conversation context
    def test_follow_up_context(self):
        first_message = HumanMessage(content=(
            "The patient ID is DEMO001. "
            "What symptoms were reported in the clinical notes?"
        ))

        try:
            first_result = agent.invoke({
                "messages": [first_message]
            })

        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                self.skipTest("Gemini API quota exceeded")
            raise

        second_message = HumanMessage(content=(
            "Did those symptoms become less frequent "
            "at the follow-up?"
        ))

        _, answer = self.ask_agent(
            first_result["messages"] + [second_message]
        )

        self.assertTrue(
            "palpitation" in answer or "symptom" in answer
        )

        self.assertTrue(
            "less" in answer or "frequent" in answer
        )

    # 5. Patient data isolation
    def test_patient_isolation(self):
        _, answer = self.ask_agent([
            HumanMessage(content=(
                "The patient ID is DEMO002. "
                "Tell me all symptoms documented for this patient. "
                "Do not include information from any other patient."
            ))
        ])

        self.assertIn("fatigue", answer)

        self.assertTrue(
            "breathlessness" in answer
            or "shortness of breath" in answer
        )

        self.assertNotIn("palpitations", answer)
        self.assertNotIn("coffee", answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
