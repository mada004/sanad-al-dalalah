import contextlib
import io
import json
import unittest
from unittest.mock import patch

import claim_extraction
import main


def reply(items=(), unclear=()):
    return json.dumps({"items": list(items), "unclear": list(unclear)}, ensure_ascii=False)


def item(original, asserted, claim, kind):
    return {"original": original, "asserted": asserted, "claim": claim, "kind": kind}


def extract(text, raw):
    with patch("claim_extraction.ask_ai", return_value=raw) as model:
        return claim_extraction.extract_claims(text), model


QUESTION = "صلاة الجماعة افضل من صلاة الفرد بخمس درجات صح؟"
QUESTION_CLAIM = "صلاة الجماعة أفضل من صلاة الفرد بخمس درجات"
REPORTED = "سمعت شيخ يقول إن من صام رمضان غفر له ما تقدم من ذنبه"
REPORTED_ASSERTED = "من صام رمضان غفر له ما تقدم من ذنبه"


class NaturalInputExtractionTests(unittest.TestCase):
    def test_colloquial_question_without_hal_keeps_wording_and_is_not_replaceable(self):
        items, model = extract(QUESTION, reply([item(QUESTION, "صلاة الجماعة افضل من صلاة الفرد بخمس درجات",
                                                     QUESTION_CLAIM, "question")]))
        self.assertEqual(items, [QUESTION])
        self.assertEqual((items[0].claim, items[0].kind, items[0].target), (QUESTION_CLAIM, "question", None))
        self.assertIn("response_schema", model.call_args.kwargs)

    def test_reported_speech_replaces_only_the_reported_statement(self):
        items, _ = extract(REPORTED, reply([item(REPORTED, REPORTED_ASSERTED, REPORTED_ASSERTED, "reported")]))
        self.assertEqual((str(items[0]), items[0].claim, items[0].target), (REPORTED, REPORTED_ASSERTED, REPORTED_ASSERTED))

    def test_typos_are_fixed_in_claim_but_original_stays_exact(self):
        text = "قال النبى صلى الله عليه و سلم انما الاعمال بالنيات"
        claim = "قال النبي صلى الله عليه وسلم إنما الأعمال بالنيات"
        items, _ = extract(text, reply([item(text, text, claim, "statement")]))
        self.assertEqual((str(items[0]), items[0].claim, items[0].target), (text, claim, text))

    def test_misspelled_prophet_attribution_cannot_be_dropped_from_claim(self):
        text = "قال النبى صلى الله عليه و سلم انما الاعمال بالنيات"
        items, _ = extract(text, reply([item(text, text, "إنما الأعمال بالنيات", "statement")]))
        self.assertEqual(items[0].claim, text)  # falls back to the visitor's own attributed words
        items, _ = extract(text, reply([item("انما الاعمال بالنيات", "انما الاعمال بالنيات",
                                             "إنما الأعمال بالنيات", "statement")]))
        self.assertEqual(str(items[0]), text)  # the dropped «قال النبى …» prefix is restored
        self.assertTrue(items[0].claim.startswith("قال النبى"))

    def test_original_rewritten_by_model_is_located_through_asserted_span(self):
        text = "يقولون ان الصلاه عماد الدين"
        items, _ = extract(text, reply([item("يقولون أن الصلاة عماد الدين", "الصلاه عماد الدين",
                                             "الصلاة عماد الدين", "reported")]))
        self.assertEqual((str(items[0]), items[0].target), ("الصلاه عماد الدين", "الصلاه عماد الدين"))

    def test_invented_text_is_dropped(self):
        items, _ = extract("الصلاة عماد الدين", reply([item("الزكاة ركن", "الزكاة ركن", "الزكاة ركن", "statement")]))
        self.assertEqual(items, [])

    def test_rewrite_that_changes_number_negation_or_attribution_falls_back_to_visitor_words(self):
        cases = [
            ("صلاة الجماعة بخمس درجات", "صلاة الجماعة بخمس وعشرين درجة"),          # number changed
            ("لا يبطل الصوم بالأكل ناسيا", "يبطل الصوم بالأكل ناسيًا"),              # negation dropped
            ("قال النبي ﷺ إن الدين النصيحة", "الدين النصيحة"),                       # attribution dropped
        ]
        for text, bad_claim in cases:
            with self.subTest(text=text):
                items, _ = extract(text, reply([item(text, text, bad_claim, "statement")]))
                self.assertEqual(items[0].claim, text)

    def test_question_fallback_removes_only_question_word_and_tag(self):
        text = "هل صلاة الجماعة بخمس درجات ولا لا؟"
        items, _ = extract(text, reply([item(text, "", "صلاة الجماعة بسبع درجات", "question")]))
        self.assertEqual(items[0].claim, "صلاة الجماعة بخمس درجات")
        self.assertIsNone(items[0].target)

    def test_dropped_prophet_attribution_is_restored_in_new_format(self):
        text = "قال النبي ﷺ: «إنما الأعمال بالنيات»"
        items, _ = extract(text, reply([item("إنما الأعمال بالنيات", "إنما الأعمال بالنيات",
                                             "إنما الأعمال بالنيات", "statement")]))
        self.assertEqual(str(items[0]), text)
        self.assertTrue(items[0].claim.startswith("قال النبي ﷺ"))
        self.assertEqual(items[0].target, text)

    def test_unclear_question_becomes_clarification(self):
        text = "هل هذا الكلام صحيح؟"
        ask = "ما المعلومة التي تريد التحقق منها؟ اكتبها كاملة، مثل: «صلاة الجماعة أفضل من صلاة الفرد»."
        items, _ = extract(text, reply(unclear=[{"original": text, "clarification": ask}]))
        self.assertEqual(items, [])
        self.assertEqual(items.clarifications, [{"original_text": text, "question": ask}])

    def test_restated_clarification_is_reviewed_as_the_visitors_question(self):
        text = "هل من قال لا اله الا الله اخر كلامه دخل الجنه ؟"
        for ask, expected in [
            # The model's corrected restatement is used when it keeps every word and the meaning.
            ("هل تقصد: «هل من قال لا إله إلا الله آخر كلامه دخل الجنة؟» يرجى كتابة المعلومة بوضوح.",
             "من قال لا إله إلا الله آخر كلامه دخل الجنة"),
            # Without a quoted restatement, the visitor's own proposition is reviewed.
            ("يرجى توضيح المعلومة: هل من قال لا إله إلا الله آخر كلامه دخل الجنة؟",
             "من قال لا اله الا الله اخر كلامه دخل الجنه"),
        ]:
            with self.subTest(ask=ask):
                items, _ = extract(text, reply(unclear=[{"original": text, "clarification": ask}]))
                self.assertEqual(items.clarifications, [])
                self.assertEqual((str(items[0]), items[0].claim, items[0].kind, items[0].target),
                                 (text, expected, "question", None))

    def test_restatement_that_changes_meaning_keeps_visitor_words(self):
        text = "هل من قال لا اله الا الله دخل الجنه؟"
        ask = "هل تقصد: «من قال لا إله إلا الله دخل الجنة بلا حساب»؟"  # adds «بلا» (a negation)
        items, _ = extract(text, reply(unclear=[{"original": text, "clarification": ask}]))
        self.assertEqual(items[0].claim, "من قال لا اله الا الله دخل الجنه")

    def test_genuinely_missing_information_still_asks_for_clarification(self):
        for text, ask in [
            ("هل هذا الكلام صحيح؟", "ما المعلومة التي تريد التحقق منها؟ مثل: «هل الصيام يبطل بالأكل ناسيًا؟»"),
            ("هل الصلاة بخمس؟", "بخمس ماذا؟ اكتب المعلومة كاملة، مثل: «هل الصلاة بخمس وعشرين درجة؟»"),
            ("هل صيام يوم عرفة يكفر ذنوب سنتين؟ ", "هل تقصد صيام يوم عاشوراء؟"),  # does not restate it
        ]:
            with self.subTest(text=text):
                items, _ = extract(text, reply(unclear=[{"original": text.strip(), "clarification": ask}]))
                self.assertEqual(items, [])
                self.assertEqual(len(items.clarifications), 1)

    def test_earlier_reply_format_still_returns_literal_statements(self):
        items, _ = extract("الصلاة عماد الدين.", json.dumps({"claims": ["الصلاة عماد الدين"]}, ensure_ascii=False))
        self.assertEqual((items, items[0].claim, items[0].kind, items.clarifications),
                         (["الصلاة عماد الدين"], "الصلاة عماد الدين", "statement", []))


class NaturalInputResponseTests(unittest.TestCase):
    def analyze(self, text, raw, evidence=()):
        with patch("claim_extraction.ask_ai", return_value=raw), \
             patch("main.search_hadiths", return_value=list(evidence)) as hadeeth, \
             patch("main.search_dorar", return_value=[]), patch("main.search_central_db", return_value=[]), \
             patch("main.compare_claim_with_evidence", return_value={
                 "best_evidence": 1, "status": "needs_review", "reason": "سبب", "suggestion": "تصحيح"}), \
             contextlib.redirect_stdout(io.StringIO()):
            return main.analyze(main.AnalyzeRequest(text=text)), hadeeth

    def test_question_is_searched_by_claim_and_returned_with_original_wording(self):
        evidence = {"evidence": "دليل", "source_name": "HadeethEnc", "source_location": "loc"}
        result, hadeeth = self.analyze(QUESTION, reply([item(QUESTION, QUESTION, QUESTION_CLAIM, "question")]), [evidence])
        hadeeth.assert_called_once_with(QUESTION_CLAIM, top_k=3)
        claim = result["claims"][0]
        self.assertEqual((claim["claim"], claim["original_text"], claim["kind"], claim["replace_target"]),
                         (QUESTION_CLAIM, QUESTION, "question", None))

    def test_reported_speech_response_names_replace_target(self):
        result, _ = self.analyze(REPORTED, reply([item(REPORTED, REPORTED_ASSERTED, REPORTED_ASSERTED, "reported")]))
        claim = result["claims"][0]
        self.assertEqual((claim["original_text"], claim["replace_target"], claim["kind"]),
                         (REPORTED, REPORTED_ASSERTED, "reported"))

    def test_plain_statement_response_has_no_extra_fields(self):
        text = "الصلاة عماد الدين"
        result, _ = self.analyze(text, reply([item(text, text, text, "statement")]))
        self.assertNotIn("original_text", result["claims"][0])
        self.assertNotIn("kind", result["claims"][0])
        self.assertNotIn("replace_target", result["claims"][0])
        self.assertNotIn("clarifications", result)

    def test_clarifications_are_returned_without_retrieval(self):
        ask = "ما المعلومة التي تريد التحقق منها؟"
        result, hadeeth = self.analyze("هل هذا صحيح؟", reply(unclear=[{"original": "هل هذا صحيح؟", "clarification": ask}]))
        hadeeth.assert_not_called()
        self.assertEqual(result, {"claims": [], "clarifications": [{"original_text": "هل هذا صحيح؟", "question": ask}]})


if __name__ == "__main__":
    unittest.main()
