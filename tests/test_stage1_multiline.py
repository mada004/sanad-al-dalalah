import contextlib
import io
import json
import os
import unittest
from unittest.mock import patch

import ai_compare
from evaluation_fixtures import evaluation

CLAIM = "إن الأعمال بالنيات"
HADITH = "قال رسول الله صلى الله عليه وسلم: إنما الأعمال بالنيات، وإنما لكل امرئ ما نوى."
# The exact Stage 1 reply from gemini-3.5-flash-lite that previously fell back to needs_review.
GEMINI_MULTILINE = "YES|6\nYES|7\nYES|8"


def candidates():
    # Ten candidates as retrieved live (3 HadeethEnc, 2 Dorar, 5 Central DB); 6, 7 and 8 are relevant.
    items = [{"evidence": f"نص غير متعلق رقم {i}", "source_name": "HadeethEnc", "source_location": f"loc-{i}"}
             for i in range(1, 11)]
    for i in (6, 7, 8):
        items[i - 1] = {"evidence": f"{HADITH} ({i})", "source_name": "القاعدة المركزية للمحتوى الإسلامي باللغات",
                        "source_location": f"central-{i}"}
    return items


class Stage1SelectionParserTests(unittest.TestCase):
    prioritized = [{"original_index": i} for i in range(1, 11)]

    def select(self, response):
        return ai_compare._stage1_selection(response.strip().upper(), self.prioritized)

    def test_exact_gemini_multiline_reply_selects_first_index(self):
        self.assertEqual(self.select(GEMINI_MULTILINE), 6)

    def test_single_line_behaviour_is_unchanged(self):
        self.assertEqual(self.select("YES|3"), 3)
        self.assertEqual(self.select("yes| 4 "), 4)
        self.assertIsNone(self.select("YES|99"))
        self.assertIsNone(self.select("YES"))
        self.assertIsNone(self.select("YES|"))
        self.assertIsNone(self.select("NO"))
        self.assertIsNone(self.select(""))

    def test_invalid_indices_are_skipped_for_the_first_retrieved_candidate(self):
        self.assertEqual(self.select("YES|99\nYES|0\nYES|7"), 7)
        self.assertIsNone(self.select("YES|99\nYES|42"))

    def test_blank_lines_and_crlf_are_ignored(self):
        self.assertEqual(self.select("YES|6\r\n\r\nYES|7\r\n"), 6)

    def test_lines_in_another_form_reject_the_reply(self):
        for response in ("YES|6\nNO", "YES|6\nالدليل رقم 7 مرتبط", "YES|6\nYES", "YES|6\nYES|seven"):
            with self.subTest(response=response):
                self.assertIsNone(self.select(response))


class Stage1MultilineComparisonTests(unittest.TestCase):
    def test_exact_gemini_reply_reaches_stage2_with_retrieved_evidence(self):
        reason = "الدليل ينص على أن الأعمال بالنيات، وهو ما تقوله المعلومة."
        stage2 = json.dumps(evaluation("supported", [CLAIM], [], "", "", reason), ensure_ascii=False)
        evidence = candidates()
        with patch("ai_compare.ask_ai", side_effect=[GEMINI_MULTILINE, stage2]) as model, \
             contextlib.redirect_stdout(io.StringIO()):
            result = ai_compare.compare_claim_with_evidence(CLAIM, evidence)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(result["best_evidence"], 6)
        self.assertEqual(result["status"], "supported")
        self.assertIn(evidence[5]["evidence"], model.call_args_list[1].args[0])

    def test_multiline_reply_without_retrieved_index_stays_needs_review(self):
        with patch("ai_compare.ask_ai", return_value="YES|11\nYES|12") as model, \
             contextlib.redirect_stdout(io.StringIO()):
            result = ai_compare.compare_claim_with_evidence(CLAIM, candidates())
        model.assert_called_once()
        self.assertIsNone(result["best_evidence"])
        self.assertEqual(result["status"], "needs_review")


# The exact single-line Stage 1 reply from gemini-3.5-flash-lite that listed nine candidates.
GEMINI_COMMA_LIST = "YES|1, YES|2, YES|4, YES|5, YES|6, YES|7, YES|8, YES|9, YES|10"


def supported_stage2():
    reason = "الدليل ينص على أن الأعمال بالنيات، وهو ما تقوله المعلومة."
    return json.dumps(evaluation("supported", [CLAIM], [], "", "", reason), ensure_ascii=False)


class CommaSeparatedSelectionTests(unittest.TestCase):
    def compare(self, replies, provider):
        with patch.dict(os.environ, {"AI_PROVIDER": provider}), \
             patch("ai_compare.ask_ai", side_effect=replies) as model, \
             contextlib.redirect_stdout(io.StringIO()):
            result = ai_compare.compare_claim_with_evidence(CLAIM, candidates())
        return result, model

    def test_parser_rejects_comma_separated_list(self):
        prioritized = [{"original_index": i} for i in range(1, 11)]
        self.assertIsNone(ai_compare._stage1_selection(GEMINI_COMMA_LIST, prioritized))
        self.assertIsNone(ai_compare._structured_stage1_reply(GEMINI_COMMA_LIST, prioritized))

    def test_ollama_comma_list_is_unchanged_single_call_needs_review(self):
        result, model = self.compare([GEMINI_COMMA_LIST], "ollama")
        model.assert_called_once()
        self.assertEqual(model.call_args.kwargs, {})
        self.assertIsNone(result["best_evidence"])
        self.assertEqual(result["status"], "needs_review")

    def test_gemini_comma_list_is_retried_once_then_valid_selection_is_used(self):
        result, model = self.compare([GEMINI_COMMA_LIST, '{"selection": "6"}', supported_stage2()], "gemini")
        self.assertEqual(model.call_count, 3)
        for call in model.call_args_list[:2]:
            enum = call.kwargs["response_schema"]["properties"]["selection"]["enum"]
            # Exactly NO plus every retrieved index (in prioritized order), nothing else.
            self.assertEqual(enum[0], "NO")
            self.assertCountEqual(enum[1:], [str(i) for i in range(1, 11)])
        self.assertNotIn("response_schema", model.call_args_list[2].kwargs)  # Stage 2 unchanged
        self.assertEqual(result["best_evidence"], 6)
        self.assertEqual(result["status"], "supported")

    def test_gemini_comma_list_twice_falls_back_to_needs_review(self):
        result, model = self.compare([GEMINI_COMMA_LIST, GEMINI_COMMA_LIST], "gemini")
        self.assertEqual(model.call_count, 2)  # one retry, no Stage 2
        self.assertIsNone(result["best_evidence"])
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("اختيار صالح", result["reason"])

    def test_gemini_out_of_range_or_invalid_json_counts_as_malformed(self):
        for replies in (['{"selection": "11"}', '{"selection": "0"}'], ["not json", '{"choice": "6"}']):
            with self.subTest(replies=replies):
                result, model = self.compare(replies, "gemini")
                self.assertEqual(model.call_count, 2)
                self.assertEqual(result["status"], "needs_review")

    def test_gemini_structured_no_is_valid_and_not_retried(self):
        with patch("ai_compare._literal_clause_candidate", return_value=None) as literal:
            result, model = self.compare(['{"selection": "NO"}'], "gemini")
        model.assert_called_once()
        literal.assert_called_once()  # existing NO fallback still applies
        self.assertEqual(result["status"], "needs_review")

    def test_gemini_valid_first_reply_is_not_retried(self):
        result, model = self.compare(['{"selection": "7"}', supported_stage2()], "gemini")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(result["best_evidence"], 7)


if __name__ == "__main__":
    unittest.main()
