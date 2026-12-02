import unittest
from unittest.mock import patch
import requests
import ai_compare
from evaluation_fixtures import evaluation, compare


class Stage2QualityTests(unittest.TestCase):
    def test_arabic_reason_is_enforced_without_translation_call(self):
        result,model=compare("المكتبة مفتوحة","المكتبة مفتوحة",evaluation(supported=["المكتبة مفتوحة"],reason="The library is open."))
        self.assertEqual(result["status"],"needs_review")
        self.assertTrue(ai_compare._has_arabic_letters(result["reason"]))
        self.assertEqual(model.call_count,2)

    def test_english_suggestion_cleared_for_arabic_input(self):
        result,_=compare("المكتبة متاحة","المكتبة متاحة للمسجلين فقط. Registered visitors only.",evaluation("needs_context",["المكتبة متاحة"],qualification="للمسجلين فقط",suggestion="Registered visitors only."))
        self.assertEqual(result["status"],"needs_context")
        self.assertEqual(result["suggestion"],"")

    def test_non_arabic_input_can_have_non_arabic_reason(self):
        result,_=compare("Library is open","Library is open",evaluation(supported=["Library is open"],reason="The evidence agrees."))
        self.assertEqual(result["status"],"supported")

    def test_vocalization_does_not_prevent_evidence_grounded_suggestion(self):
        result,_=compare("الصلوات تكفر الذنوب","الصَّلَوَاتُ تكفر الذنوب إذا اجتنب الكبائر.",evaluation("needs_context",["الصلوات تكفر الذنوب"],qualification="إذا اجتنب الكبائر",suggestion="الصلوات تكفر الذنوب إذا اجتنب الكبائر."))
        self.assertEqual(result["status"],"needs_context")
        self.assertTrue(result["suggestion"])
