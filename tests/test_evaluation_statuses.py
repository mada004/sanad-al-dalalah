import unittest
from unittest.mock import patch
import requests
import ai_compare
from evaluation_fixtures import evaluation, compare


class EvaluationStatusTests(unittest.TestCase):
    def test_all_four_statuses_survive_one_evaluation(self):
        claim="المكتبة مفتوحة، والدخول مجاني."
        cases=[evaluation(supported=[claim]),
               evaluation("partially_supported", ["المكتبة مفتوحة"], ["الدخول مجاني"]),
               evaluation("needs_context", ["المكتبة مفتوحة"], qualification="للمسجلين فقط"),
               evaluation("needs_review")]
        for response in cases:
            with self.subTest(status=response["status"]):
                result, model=compare(claim,"المكتبة مفتوحة للمسجلين فقط، والدخول مجاني.",response)
                self.assertEqual(result["status"],response["status"])
                self.assertEqual(model.call_count,2)
                self.assertEqual(set(result),{"best_evidence","status","reason","suggestion"})

    def test_invalid_status_and_wrong_field_types_fail_closed(self):
        for response in [None,[],evaluation("unknown"),evaluation(supported="المكتبة مفتوحة"),
                         evaluation(qualification=[]),evaluation(reason=None),evaluation(suggestion=None)]:
            with self.subTest(response=response):
                result,_=compare("المكتبة مفتوحة","المكتبة مفتوحة",response)
                self.assertEqual(result["status"],"needs_review")
                self.assertEqual(result["suggestion"],"")

    def test_supported_requires_no_unsupported_or_qualification(self):
        for response in [evaluation(),evaluation(supported=["المكتبة مفتوحة"],unsupported=["المكتبة مفتوحة"]),
                         evaluation(supported=["المكتبة مفتوحة"],qualification="فقط")]:
            self.assertEqual(ai_compare._structured_evaluation("المكتبة مفتوحة","المكتبة مفتوحة",response)["status"],"needs_review")

    def test_all_four_statuses_keep_public_analyze_contract(self):
        import contextlib, io, json, main
        cases=[("المكتبة مفتوحة", "المكتبة مفتوحة", evaluation(supported=["المكتبة مفتوحة"])),
               ("المكتبة مفتوحة، والدخول مجاني", "المكتبة مفتوحة", evaluation("partially_supported",["المكتبة مفتوحة"],["الدخول مجاني"])),
               ("المكتبة متاحة", "المكتبة متاحة للمسجلين فقط", evaluation("needs_context",["المكتبة متاحة"],qualification="للمسجلين فقط")),
               ("المكتبة مفتوحة", "المكتبة مغلقة", evaluation("needs_review"))]
        for claim,text,response in cases:
            evidence={"evidence":text,"source_name":"reference","source_location":"location"}
            with self.subTest(status=response["status"]), patch("main.extract_claims",return_value=[claim]), patch("main.search_hadiths",return_value=[evidence]), patch("main.search_dorar",return_value=[]), patch("main.search_central_db",return_value=[]), patch("ai_compare.ask_ai",side_effect=["YES|1",json.dumps(response)]) as model, contextlib.redirect_stdout(io.StringIO()):
                result=main.analyze(main.AnalyzeRequest(text=claim))["claims"][0]
                self.assertEqual(result["status"],response["status"])
                self.assertEqual(result["evidence"],[evidence])
                self.assertEqual(set(result),{"claim","status","evidence","reason","suggestion"})
                self.assertEqual(model.call_count,2)

    def test_attached_arabic_conjunction_is_not_a_new_proposition_requirement(self):
        self.assertTrue(ai_compare._anchored("الدخول مجاني","المكتبة مفتوحة، والدخول مجاني."))
        self.assertFalse(ai_compare._anchored("الدخول مجاني","الدخول غير مجاني."))
