"""Structured Stage 2 responses for isolated unit checks, never runtime tests."""
import contextlib
import io
import json
from unittest.mock import patch
import ai_compare


def evaluation(status="supported", supported=None, unsupported=None, qualification="", suggestion="", reason="الدليل يثبت المعنى المذكور."):
    return {"status": status, "reason": reason,
            "supported_components": [] if supported is None else supported,
            "unsupported_components": [] if unsupported is None else unsupported,
            "missing_qualification": qualification, "suggestion": suggestion}


def compare(claim, evidence, result, selection="YES|1"):
    with patch("ai_compare.ask_ai", side_effect=[selection, json.dumps(result, ensure_ascii=False)]) as model, contextlib.redirect_stdout(io.StringIO()):
        answer = ai_compare.compare_claim_with_evidence(claim, [{"evidence": evidence}])
    return answer, model
