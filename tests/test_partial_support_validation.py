import unittest
from unittest.mock import patch
import requests
import ai_compare
from evaluation_fixtures import evaluation, compare


class PartialSupportTests(unittest.TestCase):
    def test_genuine_compound_partial_support(self):
        claim="المكتبة مفتوحة، والدخول مجاني."
        result,_=compare(claim,"المكتبة مفتوحة.",evaluation("partially_supported",["المكتبة مفتوحة"],["الدخول مجاني"],suggestion="المكتبة مفتوحة."))
        self.assertEqual(result["status"],"partially_supported")
        self.assertEqual(result["suggestion"],"المكتبة مفتوحة.")

    def test_missing_or_duplicate_components_cannot_be_partial(self):
        for response in [evaluation("partially_supported",["المكتبة مفتوحة"]),
                         evaluation("partially_supported",unsupported=["المكتبة مفتوحة"]),
                         evaluation("partially_supported",["المكتبة مفتوحة"],["المكتبة مفتوحة"]),
                         evaluation("partially_supported",["المكتبة مفتوحة"],["مفتوحة"])]:
            result,_=compare("المكتبة مفتوحة","المكتبة مفتوحة",response)
            self.assertEqual(result["status"],"needs_review")

    def test_single_proposition_semantics_remain_in_the_one_prompt(self):
        result,model=compare("والصدق وحده كاف لدخول الجنة","الصدق من الأخلاق الحميدة",evaluation("needs_review"))
        prompt=model.call_args_list[1].args[0]
        self.assertIn("لا تفصل الموضوع عن خبره",prompt)
        self.assertIn("قيد الكفاية",prompt)
        self.assertIn("Shared topic alone",prompt)
        self.assertEqual(result["status"],"needs_review")
