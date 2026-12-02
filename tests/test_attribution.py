import contextlib
import io
import json
import os
import unittest
from unittest.mock import patch

import ai_compare
import claim_extraction
import main
from evaluation_fixtures import evaluation

TEXT = "قال النبي صلى الله عليه وسلم إن الأعمال بالنيات."
CLAIM = "قال النبي صلى الله عليه وسلم إن الأعمال بالنيات"
SHORT = {
    "evidence": "الأعمال بالنيات.",
    "source_name": "القاعدة المركزية للمحتوى الإسلامي باللغات",
    "source_location": "نتيجة موثقة من القاعدة المركزية",
}
NARRATION = {
    "evidence": "عن عمر بن الخطاب رضي الله عنه قال: قال رسول الله صلى الله عليه وسلم: "
                "«إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى».",
    "source_name": "HadeethEnc",
    "source_location": "صحيح البخاري (1)، صحيح مسلم (1907).",
}


def supported(claim):
    reason = "الدليل ينص على أن الأعمال بالنيات كما في المعلومة."
    return json.dumps(evaluation("supported", [claim], [], "", "", reason), ensure_ascii=False)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class AttributionExtractionTests(unittest.TestCase):
    def extract(self, text, selected):
        with patch("claim_extraction.ask_ai", return_value=json.dumps({"claims": [selected]}, ensure_ascii=False)) as model:
            return claim_extraction.extract_claims(text), model

    def test_dropped_attribution_is_restored_as_exact_span(self):
        claims, model = self.extract(TEXT, "إن الأعمال بالنيات")
        self.assertEqual(claims, [CLAIM])
        self.assertIn("قال النبي ﷺ", model.call_args.args[0])

    def test_quoted_statement_keeps_attribution_and_closing_quote(self):
        claims, _ = self.extract("قال النبي ﷺ: «إنما الأعمال بالنيات» وهذا أصل.", "إنما الأعمال بالنيات")
        self.assertEqual(claims, ["قال النبي ﷺ: «إنما الأعمال بالنيات»"])

    def test_vocalized_and_reported_forms(self):
        for text, selected, expected in [
            ("أخبر النبيُّ ﷺ أن الصلاة عماد الدين.", "الصلاة عماد الدين", "أخبر النبيُّ ﷺ أن الصلاة عماد الدين"),
            ("عن رسول الله صلى الله عليه وسلم أنه قال: الدين النصيحة.", "الدين النصيحة",
             "عن رسول الله صلى الله عليه وسلم أنه قال: الدين النصيحة"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.extract(text, selected)[0], [expected])

    def test_attribution_already_kept_and_unattributed_claims_unchanged(self):
        self.assertEqual(self.extract(TEXT, CLAIM)[0], [CLAIM])
        self.assertEqual(self.extract("قال العلماء إن الصلاة واجبة.", "إن الصلاة واجبة")[0], ["إن الصلاة واجبة"])
        self.assertEqual(self.extract("الصلاة عماد الدين. الزكاة ركن.", "الزكاة ركن")[0], ["الزكاة ركن"])


class AttributedEvidenceSelectionTests(unittest.TestCase):
    def compare(self, evidence, replies, provider="ollama"):
        with patch.dict(os.environ, {"AI_PROVIDER": provider}), \
             patch("ai_compare.ask_ai", side_effect=replies) as model, quiet():
            result = ai_compare.compare_claim_with_evidence(CLAIM, evidence)
        return result, model

    def test_wording_only_choice_is_replaced_by_attributed_narration(self):
        # Stage 1 picks the short excerpt; the attribution pass offers only the narration.
        result, model = self.compare([SHORT, NARRATION], ["YES|1", "YES|2", supported(CLAIM)])
        self.assertEqual(model.call_count, 3)
        first, second, stage2 = (call.args[0] for call in model.call_args_list)
        self.assertIn("Prefer a candidate that contains", first)
        self.assertIn("الدليل رقم 2", second)
        self.assertNotIn("الدليل رقم 1", second)
        self.assertIn(NARRATION["evidence"], stage2)
        self.assertEqual(result["best_evidence"], 2)
        self.assertEqual(result["status"], "supported")

    def test_attributed_narration_chosen_first_needs_no_extra_call(self):
        result, model = self.compare([SHORT, NARRATION], ["YES|2", supported(CLAIM)])
        self.assertEqual(model.call_count, 2)
        self.assertEqual(result["best_evidence"], 2)
        self.assertEqual(result["status"], "supported")

    def test_attribution_pass_rejecting_keeps_choice_but_not_full_support(self):
        result, model = self.compare([SHORT, NARRATION], ["YES|1", "NO", supported(CLAIM)])
        self.assertEqual(model.call_count, 3)
        self.assertEqual(result["best_evidence"], 1)
        self.assertEqual(result["status"], "needs_review")

    def test_only_short_excerpt_cannot_fully_support_attributed_claim(self):
        result, model = self.compare([SHORT], ["YES|1", supported(CLAIM)])
        self.assertEqual(model.call_count, 2)  # no attributed candidate, so no extra pass
        self.assertEqual(result["best_evidence"], 1)
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("النبي ﷺ", result["reason"])
        self.assertEqual(result["suggestion"], "")

    def test_gemini_attribution_pass_is_limited_to_attributed_indices(self):
        replies = ['{"selection": "1"}', '{"selection": "2"}', supported(CLAIM)]
        result, model = self.compare([SHORT, NARRATION], replies, provider="gemini")
        enum = model.call_args_list[1].kwargs["response_schema"]["properties"]["selection"]["enum"]
        self.assertEqual(enum, ["NO", "2"])
        self.assertEqual(result["best_evidence"], 2)
        self.assertEqual(result["status"], "supported")

    def test_unattributed_claim_with_short_excerpt_is_unchanged(self):
        claim = "إن الأعمال بالنيات"
        with patch("ai_compare.ask_ai", side_effect=["YES|1", supported(claim)]) as model, quiet():
            result = ai_compare.compare_claim_with_evidence(claim, [SHORT, NARRATION])
        self.assertEqual(model.call_count, 2)
        self.assertNotIn("Prefer a candidate that contains", model.call_args_list[0].args[0])
        self.assertEqual(result["status"], "supported")


class AttributedAnalyzeResponseTests(unittest.TestCase):
    def analyze(self, hadeethenc, central, replies):
        with patch("main.extract_claims", return_value=[CLAIM]), \
             patch("main.search_hadiths", return_value=hadeethenc), \
             patch("main.search_dorar", return_value=[]), \
             patch("main.search_central_db", return_value=central), \
             patch("ai_compare.ask_ai", side_effect=replies), quiet():
            return main.analyze(main.AnalyzeRequest(text=TEXT))["claims"][0]

    def test_narration_and_source_are_returned_as_retrieved(self):
        # Candidate order in main: HadeethEnc first, then Central DB.
        response = self.analyze([NARRATION], [SHORT], ["YES|2", "YES|1", supported(CLAIM)])
        self.assertEqual(response["claim"], CLAIM)
        self.assertEqual(response["status"], "supported")
        self.assertEqual(response["evidence"], [NARRATION])

    def test_only_short_excerpt_response(self):
        response = self.analyze([], [SHORT], ["YES|1", supported(CLAIM)])
        self.assertEqual(response["status"], "needs_review")
        self.assertEqual(response["evidence"], [SHORT])


if __name__ == "__main__":
    unittest.main()
