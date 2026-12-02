import unittest
from unittest.mock import patch
import requests
import ai_compare
from evaluation_fixtures import evaluation, compare


class EvaluationGroundingTests(unittest.TestCase):
    def test_empty_component_is_malformed(self):
        result,_=compare("المكتبة مفتوحة","المكتبة مفتوحة",evaluation(supported=[""]))
        self.assertEqual(result["status"],"needs_review")

    def test_unsupported_suggestion_cleared_without_reinterpreting_status(self):
        response=evaluation("partially_supported",["المكتبة مفتوحة"],["الدخول مجاني"],suggestion="المكتبة تفتح كل يوم مجانا.")
        result,model=compare("المكتبة مفتوحة، والدخول مجاني.","المكتبة مفتوحة.",response)
        self.assertEqual(result["status"],"partially_supported")
        self.assertEqual(result["suggestion"],"")
        self.assertEqual(model.call_count,2)

    def test_current_pair_only_in_stage2_prompt(self):
        result,model=compare("المكتبة مفتوحة","المكتبة مفتوحة",evaluation(supported=["المكتبة مفتوحة"]))
        prompt=model.call_args_list[1].args[0]
        self.assertIn("المعلومة الحالية",prompt)
        self.assertIn("الدليل المختار",prompt)
        self.assertNotIn("previous evaluation",prompt)

    def test_semantically_equivalent_component_need_not_be_literal(self):
        result,model=compare("الصدق من الأخلاق التي حث عليها الإسلام.","الصدق من الأخلاق الحميدة التي حث الإسلام عليها.",evaluation(supported=["الصدق من الأخلاق الحميدة التي حث الإسلام عليها"]))
        self.assertEqual(result["status"],"supported")
        self.assertEqual(model.call_count,2)
