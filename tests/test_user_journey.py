import contextlib
import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

import ai_compare
import claim_extraction
import dorar
import main


class GreetingAndIntroductionTests(unittest.TestCase):
    def extract(self, text, claims):
        reply = json.dumps({"claims": claims}, ensure_ascii=False)
        with patch("claim_extraction.ask_ai", return_value=reply) as model:
            return claim_extraction.extract_claims(text), model.call_args.args[0]

    def test_prompt_treats_greetings_and_topic_introductions_as_non_assertive(self):
        _, prompt = self.extract("السلام عليكم، اليوم بتكلم عن الإسلام", [])
        self.assertIn("introduce the speaker or announce the topic", prompt)
        self.assertIn("اليوم بتكلم عن الإسلام", prompt)

    def test_greeting_only_returns_no_claims(self):
        with patch("main.extract_claims", return_value=[]):
            self.assertEqual(main.analyze(main.AnalyzeRequest(text="السلام عليكم"))["claims"], [])

    def test_passage_with_opening_keeps_attributed_claim(self):
        text = "السلام عليكم، اليوم بتكلم عن الإسلام. قال النبي ﷺ: «إنما الأعمال بالنيات». وصلاة الجماعة بخمس درجات."
        claims, _ = self.extract(text, ["إنما الأعمال بالنيات", "وصلاة الجماعة بخمس درجات"])
        self.assertEqual(claims, ["قال النبي ﷺ: «إنما الأعمال بالنيات»", "وصلاة الجماعة بخمس درجات"])


class PublicRequestLimitTests(unittest.TestCase):
    def test_overlong_text_is_rejected_by_request_validation(self):
        # FastAPI turns this into a 422 before analyze() runs, so no model call is made.
        main.AnalyzeRequest(text="أ" * main.MAX_TEXT_LENGTH)
        with self.assertRaises(ValidationError):
            main.AnalyzeRequest(text="أ" * (main.MAX_TEXT_LENGTH + 1))


class DorarListNumberTests(unittest.TestCase):
    def test_result_list_number_is_not_part_of_the_narration(self):
        html = ('<div class="hadith">1 - صلاةُ الجمَاعةِ أفضَلُ من صلاةِ الفذِّ <span>بخمسٍ</span>  وعشرينَ دَرَجةً <span>.</span></div>'
                '<div class="hadith-info">الراوي: أبو هريرة</div>'
                '<div class="hadith">12- حديث 1 - داخلي</div>')
        response = MagicMock()
        response.json.return_value = {"ahadith": {"result": html}}
        with patch("dorar.requests.get", return_value=response):
            results = dorar.search_dorar("صلاة الجماعة")
        self.assertEqual(results[0]["evidence"], "صلاةُ الجمَاعةِ أفضَلُ من صلاةِ الفذِّ بخمسٍ وعشرينَ دَرَجةً.")
        self.assertEqual(results[0]["source_location"], "الراوي: أبو هريرة")
        self.assertEqual(results[1]["evidence"], "حديث 1 - داخلي")


RAMADAN_CLAIM = "ومن صام رمضان غفر له ما تقدم من ذنبه."
RAMADAN_EVIDENCE = '"من صام رمضان إيمانًا واحتسابًا غُفر له ما تقدم من ذنبه"'
REASON = "الدليل يثبت جوهر مغفرة الذنوب لمن صام رمضان، ولكنه يورد شرطًا مهمًا وهو \"إيمانًا واحتسابًا\" الذي أغفلته المعلومة الحالية."
# The exact gemini-3.5-flash-lite Stage 2 reply: needs_context, but the missing
# condition is also listed as an unsupported component, so the fields are inconsistent.
INCONSISTENT = "```json\n" + json.dumps({
    "supported_components": ["غفر له ما تقدم من ذنبه لمن صام رمضان"],
    "unsupported_components": ["الصيام المطلق لرمضان دون قيد الإيمان والاحتساب"],
    "missing_qualification": "إيمانًا واحتسابًا",
    "status": "needs_context", "reason": REASON,
    "suggestion": RAMADAN_EVIDENCE,
}, ensure_ascii=False) + "\n```"
CONSISTENT = json.dumps({
    "supported_components": ["غفر له ما تقدم من ذنبه لمن صام رمضان"],
    "unsupported_components": [],
    "missing_qualification": "إيمانًا واحتسابًا",
    "status": "needs_context", "reason": REASON,
    "suggestion": RAMADAN_EVIDENCE,
}, ensure_ascii=False)


class Stage2RetryTests(unittest.TestCase):
    def compare(self, replies, provider):
        with patch.dict(os.environ, {"AI_PROVIDER": provider}), \
             patch("ai_compare.ask_ai", side_effect=replies) as model, \
             contextlib.redirect_stdout(io.StringIO()):
            result = ai_compare.compare_claim_with_evidence(RAMADAN_CLAIM, [{"evidence": RAMADAN_EVIDENCE}])
        return result, model

    def test_gemini_inconsistent_reply_is_retried_once_with_note(self):
        result, model = self.compare(['{"selection": "1"}', INCONSISTENT, CONSISTENT], "gemini")
        self.assertEqual(model.call_count, 3)
        first, retry = model.call_args_list[1].args[0], model.call_args_list[2].args[0]
        self.assertNotIn("could not be used", first)
        self.assertIn("could not be used", retry)
        self.assertNotIn("الصيام المطلق", retry)  # the rejected reply is never echoed back
        self.assertEqual(result["status"], "needs_context")
        self.assertEqual(result["suggestion"], RAMADAN_EVIDENCE)

    def test_gemini_two_inconsistent_replies_fall_back(self):
        result, model = self.compare(['{"selection": "1"}', INCONSISTENT, INCONSISTENT], "gemini")
        self.assertEqual(model.call_count, 3)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["suggestion"], "")

    def test_gemini_valid_first_reply_is_not_retried(self):
        result, model = self.compare(['{"selection": "1"}', CONSISTENT], "gemini")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(result["status"], "needs_context")

    def test_ollama_stage2_is_unchanged_single_call(self):
        result, model = self.compare(["YES|1", INCONSISTENT], "ollama")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(result["status"], "needs_review")


CONGREGATION_CLAIM = "صلاة الجماعة أفضل من صلاة الفرد بخمس درجات."
DORAR_25 = "صلاةُ الجمَاعةِ أفضَلُ من صلاةِ الفذِّ بخمسٍ وعشرينَ دَرَجةً."
HADEETHENC_27 = ("عن عبد الله بن عمر رضي الله عنهما أَنَّ رَسُولَ اللَّهِ صلى الله عليه وسلم قَالَ: "
                 "«صلاةُ الجَمَاعَة أَفضَلُ من صَلاَة الفَذِّ بِسَبعٍ وعِشرِين دَرَجَة».")
# The exact gemini-3.5-flash-lite Stage 2 reply that labelled the wrong number as partial support.
PARTIAL_WRONG_NUMBER = json.dumps({
    "supported_components": ["صلاة الجماعة أفضل من صلاة الفرد"],
    "unsupported_components": ["بخمس درجات"],
    "missing_qualification": "", "status": "partially_supported",
    "reason": "الدليل يثبت أن صلاة الجماعة أفضل من صلاة الفرد، لكنه يذكر أن الفضل هو خمس وعشرون درجة وليس خمس درجات كما ورد في المعلومة.",
    "suggestion": DORAR_25,
}, ensure_ascii=False)


def stage2(status, supported, unsupported=(), qualification="", suggestion="", reason="الدليل يثبت المعنى المذكور."):
    return json.dumps({"supported_components": list(supported), "unsupported_components": list(unsupported),
                       "missing_qualification": qualification, "status": status,
                       "reason": reason, "suggestion": suggestion}, ensure_ascii=False)


class NumericConflictTests(unittest.TestCase):
    def compare(self, claim, evidence, reply):
        with patch("ai_compare.ask_ai", side_effect=["YES|1", reply]), contextlib.redirect_stdout(io.StringIO()):
            return ai_compare.compare_claim_with_evidence(claim, [{"evidence": evidence}])

    def test_different_number_for_same_fact_is_needs_review_with_evidence_correction(self):
        result = self.compare(CONGREGATION_CLAIM, DORAR_25, PARTIAL_WRONG_NUMBER)
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("5", result["reason"])
        self.assertIn("25", result["reason"])
        self.assertEqual(result["suggestion"], DORAR_25)

    def test_model_supported_without_suggestion_gets_exact_quoted_correction(self):
        result = self.compare(CONGREGATION_CLAIM, HADEETHENC_27, stage2("supported", [CONGREGATION_CLAIM]))
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["suggestion"], "صلاةُ الجَمَاعَة أَفضَلُ من صَلاَة الفَذِّ بِسَبعٍ وعِشرِين دَرَجَة")

    def test_model_needs_review_reason_is_kept(self):
        reply = stage2("needs_review", [], ["صلاة الجماعة بخمس درجات"], reason="الدليل يذكر خمسًا وعشرين درجة لا خمسًا.")
        result = self.compare(CONGREGATION_CLAIM, DORAR_25, reply)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["reason"], "الدليل يذكر خمسًا وعشرين درجة لا خمسًا.")
        self.assertEqual(result["suggestion"], DORAR_25)

    def test_same_number_in_words_or_digits_stays_supported(self):
        for claim in ("صلاة الجماعة أفضل من صلاة الفرد بخمس وعشرين درجة", "صلاة الجماعة أفضل من صلاة الفرد ب25 درجة"):
            with self.subTest(claim=claim):
                result = self.compare(claim, DORAR_25, stage2("supported", [claim]))
                self.assertEqual(result["status"], "supported")

    def test_numbers_counting_different_things_or_no_number_are_unchanged(self):
        result = self.compare("صلاة الجماعة أفضل من صلاة الفرد بخمس مراتب", DORAR_25,
                              stage2("supported", ["صلاة الجماعة أفضل من صلاة الفرد بخمس مراتب"]))
        self.assertEqual(result["status"], "supported")
        result = self.compare("صلاة الجماعة أفضل من صلاة الفرد", DORAR_25,
                              stage2("supported", ["صلاة الجماعة أفضل من صلاة الفرد"]))
        self.assertEqual(result["status"], "supported")

if __name__ == "__main__":
    unittest.main()
