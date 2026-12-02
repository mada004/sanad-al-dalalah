import unittest
from unittest.mock import patch
import requests
import ai_compare
from evaluation_fixtures import evaluation, compare


class SemanticReasonTests(unittest.TestCase):
    def test_arabic_semantic_explanation_needs_no_literal_quotation(self):
        reason="النص المرجعي يؤكد المعنى نفسه دون تغيير جوهري."
        result,model=compare("المكتبة مفتوحة","المكتبة مفتوحة",evaluation(supported=["المكتبة مفتوحة"],reason=reason))
        self.assertEqual(result["status"],"supported")
        self.assertEqual(result["reason"],reason)
        self.assertEqual(model.call_count,2)

    def test_malformed_response_falls_back_without_model_repair(self):
        for response in ["not json","[]",'{"status":"supported"}',"null"]:
            with self.subTest(response=response), patch("ai_compare.ask_ai",return_value=response) as model:
                result=ai_compare._evaluate_stage2("المكتبة مفتوحة","المكتبة مفتوحة")
                self.assertEqual(result["status"],"needs_review")
                model.assert_called_once()

    def test_request_failure_falls_back_without_retry(self):
        with patch("ai_compare.ask_ai",side_effect=requests.Timeout) as model:
            result=ai_compare._evaluate_stage2("المكتبة مفتوحة","المكتبة مفتوحة")
        self.assertEqual(result["status"],"needs_review")
        model.assert_called_once()
