"""Offline regression checks of the public Arabic/English comparison API."""

import contextlib
import io
import json
import unicodedata
import unittest
from unittest.mock import patch

import requests

from ai_compare import compare_claim_with_evidence


class ComparisonCases:
    def setUp(self):
        http_patch = patch.object(
            requests.sessions.Session,
            "request",
            side_effect=AssertionError("Real HTTP requests are forbidden in these tests."),
        )
        self.http = http_patch.start()
        self.addCleanup(http_patch.stop)
        self.addCleanup(self.http.assert_not_called)

        model_patch = patch(
            "ai_compare.ask_ai",
            side_effect=AssertionError("Unexpected model call: supply a mocked response."),
        )
        self.model = model_patch.start()
        self.addCleanup(model_patch.stop)

    def compare(self, candidates):
        with contextlib.redirect_stdout(io.StringIO()):
            return compare_claim_with_evidence(self.claim, candidates)

    def selected_candidates(self):
        # Use index 2 to check original candidate numbering, not ranked position.
        return [{"evidence": self.unrelated}, {"evidence": self.claim}]

    def assert_reason_language(self, reason):
        self.assertTrue(reason.strip())
        letters = [char for char in reason if char.isalpha()]
        self.assertTrue(letters)
        arabic = ["ARABIC" in unicodedata.name(char, "") for char in letters]
        if self.language == "Arabic":
            self.assertTrue(all(arabic), reason)
        else:
            self.assertFalse(any(arabic), reason)
            self.assertTrue(all(char.isascii() for char in letters), reason)

    def assert_fallback(self, result, selected, message):
        self.assertEqual(set(result), {"best_evidence", "status", "reason", "suggestion"})
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["best_evidence"], selected)
        self.assertEqual(result["reason"], message)
        self.assertEqual(result["suggestion"], "")
        self.assert_reason_language(result["reason"])

    def test_empty_evidence(self):
        self.assert_fallback(self.compare([]), None, self.empty_message)
        self.model.assert_not_called()

    def test_unrelated_evidence_stage1_no(self):
        self.model.side_effect = ["NO"]
        result = self.compare([{"evidence": self.unrelated}])
        self.assert_fallback(result, None, self.unrelated_message)
        self.model.assert_called_once()

    def test_stage1_timeout(self):
        self.model.side_effect = requests.Timeout("Mocked Stage 1 timeout")
        result = self.compare(self.selected_candidates())
        self.assert_fallback(result, None, self.selection_error_message)
        self.model.assert_called_once()

    def test_stage2_timeout_preserves_selection(self):
        self.model.side_effect = ["YES|2", requests.Timeout("Mocked Stage 2 timeout")]
        result = self.compare(self.selected_candidates())
        self.assert_fallback(result, 2, self.evaluation_error_message)
        self.assertEqual(self.model.call_count, 2)

    def test_invalid_stage2_json_preserves_selection(self):
        self.model.side_effect = ["YES|2", "not valid JSON"]
        result = self.compare(self.selected_candidates())
        self.assert_fallback(result, 2, self.evaluation_error_message)
        self.assertEqual(self.model.call_count, 2)

    def test_supported_reason_in_claim_language(self):
        response = {
            "supported_components": [self.claim],
            "unsupported_components": [],
            "missing_qualification": "",
            "status": "supported",
            "reason": self.supported_reason,
            "suggestion": "",
        }
        self.model.side_effect = ["YES|2", json.dumps(response, ensure_ascii=False)]
        result = self.compare(self.selected_candidates())
        self.assertEqual(result, {
            "best_evidence": 2,
            "status": "supported",
            "reason": self.supported_reason,
            "suggestion": "",
        })
        self.assert_reason_language(result["reason"])
        self.assertEqual(self.model.call_count, 2)


class ArabicComparisonTests(ComparisonCases, unittest.TestCase):
    language = "Arabic"
    claim = "المكتبة مفتوحة للزوار."
    unrelated = "عدد شهور السنة اثنا عشر."
    supported_reason = "الدليل يؤكد أن المكتبة مفتوحة للزوار."
    empty_message = "لم يتم العثور على دليل مناسب للمقارنة."
    unrelated_message = "لم يتم العثور على دليل يرتبط بجزء جوهري من المعلومة بما يكفي للمقارنة."
    selection_error_message = "تعذر اختيار الدليل بسبب خلل في خدمة التحليل. لم يكتمل التقييم؛ حاول مرة أخرى."
    evaluation_error_message = "تعذر تحليل تقييم الذكاء الاصطناعي بصورة موثوقة. راجع المعلومة والدليل المختار."


class EnglishComparisonTests(ComparisonCases, unittest.TestCase):
    language = "English"
    claim = "The library is open to visitors."
    unrelated = "A year has twelve months."
    supported_reason = "The selected evidence confirms that the library is open to visitors."
    empty_message = "No suitable evidence was found for comparison."
    unrelated_message = "No evidence sufficiently related to a substantive part of the claim was found for comparison."
    selection_error_message = "Evidence selection failed because the analysis service encountered an error. Evaluation is incomplete; please try again."
    evaluation_error_message = "The AI evaluation could not be processed reliably. Review the claim and selected evidence."


if __name__ == "__main__":
    unittest.main()
