import unittest
from unittest.mock import patch
import requests
import ai_compare
from evaluation_fixtures import evaluation, compare


class FactualCorrectionTests(unittest.TestCase):
    def test_explicit_evidence_correction_preserved(self):
        for claim,evidence in [("أركان الإسلام 3","أركان الإسلام خمسة."),("المقاعد سبعة","المقاعد اثنا عشر.")]:
            with self.subTest(claim=claim):
                result,model=compare(claim,evidence,evaluation("needs_review",unsupported=[claim],suggestion=evidence,reason="الدليل يذكر عددًا مختلفًا عن المعلومة."))
                self.assertEqual(result["suggestion"],evidence)
                self.assertEqual(result["status"],"needs_review")
                self.assertEqual(model.call_count,2)

    def test_insufficient_evidence_has_no_forced_correction(self):
        result,model=compare("المقاعد سبعة","المقاعد موجودة",evaluation("needs_review",unsupported=["المقاعد سبعة"]))
        self.assertEqual(result["suggestion"],"")
        self.assertEqual(model.call_count,2)

    def test_fabricated_correction_rejected(self):
        result,_=compare("المقاعد سبعة","المقاعد موجودة",evaluation("needs_review",suggestion="المقاعد اثنا عشر."))
        self.assertEqual(result["suggestion"],"")
