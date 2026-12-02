import unittest
from unittest.mock import patch
import requests
import ai_compare
from evaluation_fixtures import evaluation, compare


class ConsolidatedStage2Tests(unittest.TestCase):
    def test_genuine_context_keeps_explicit_condition(self):
        result,model=compare("المكتبة متاحة للزوار","المكتبة متاحة للزوار المسجلين فقط.",evaluation("needs_context",["المكتبة متاحة للزوار"],qualification="المسجلين فقط",suggestion="المكتبة متاحة للزوار المسجلين فقط."))
        self.assertEqual(result["status"],"needs_context")
        self.assertTrue(result["suggestion"])
        self.assertEqual(model.call_count,2)

    def test_context_requires_evidence_supplied_missing_qualification(self):
        for qualification in ["","بعد التسجيل","المكتبة متاحة"]:
            result,_=compare("المكتبة متاحة","المكتبة متاحة للمسجلين فقط",evaluation("needs_context",["المكتبة متاحة"],qualification=qualification))
            self.assertEqual(result["status"],"needs_review")

    def test_context_suggestion_must_include_identified_condition(self):
        result,_=compare("المكتبة متاحة","المكتبة متاحة للمسجلين فقط",evaluation("needs_context",["المكتبة متاحة"],qualification="للمسجلين فقط",suggestion="المكتبة متاحة"))
        self.assertEqual(result["status"],"needs_context")
        self.assertEqual(result["suggestion"],"")

    def test_supported_clears_unnecessary_suggestion(self):
        result,model=compare("المكتبة مفتوحة","المكتبة مفتوحة",evaluation(supported=["المكتبة مفتوحة"],suggestion="المكتبة مفتوحة"))
        self.assertEqual(result["status"],"supported")
        self.assertEqual(result["suggestion"],"")
        self.assertEqual(model.call_count,2)

    def test_insufficient_evidence_cannot_supply_context(self):
        result,_=compare("المكتبة مفتوحة","المكتبة موجودة",evaluation("needs_context",["المكتبة مفتوحة"],qualification="للمسجلين فقط"))
        self.assertEqual(result["status"],"needs_review")
