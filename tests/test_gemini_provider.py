import os
import unittest
from unittest.mock import MagicMock, patch

import requests

import ai_compare


def _response(payload):
    response = MagicMock()
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


class ProviderSelectionTests(unittest.TestCase):
    def test_default_provider_is_ollama(self):
        env = {k: v for k, v in os.environ.items() if k != "AI_PROVIDER"}
        with patch.dict(os.environ, env, clear=True), \
             patch("ai_compare.requests.post", return_value=_response({"response": " ok "})) as post:
            self.assertEqual(ai_compare.ask_ai("p"), "ok")
        self.assertEqual(post.call_args.args[0], ai_compare.OLLAMA_URL)
        self.assertEqual(post.call_args.kwargs["json"]["model"], ai_compare.MODEL_NAME)

    def test_ollama_request_ignores_response_schema(self):
        env = {k: v for k, v in os.environ.items() if k != "AI_PROVIDER"}
        with patch.dict(os.environ, env, clear=True), \
             patch("ai_compare.requests.post", return_value=_response({"response": "ok"})) as post:
            ai_compare.ask_ai("p", response_schema={"type": "OBJECT"})
        self.assertEqual(post.call_args.kwargs["json"],
                         {"model": ai_compare.MODEL_NAME, "prompt": "p", "stream": False, "think": False})

    def test_unknown_provider_raises_value_error(self):
        with patch.dict(os.environ, {"AI_PROVIDER": "other"}), \
             patch("ai_compare.requests.post") as post, self.assertRaises(ValueError):
            ai_compare.ask_ai("p")
        post.assert_not_called()


class GeminiProviderTests(unittest.TestCase):
    env = {"AI_PROVIDER": "gemini", "GEMINI_API_KEY": "test-secret-key"}

    def test_sends_prompt_with_key_in_header_only(self):
        payload = {"candidates": [{"content": {"parts": [{"text": "YES|1"}]}}]}
        with patch.dict(os.environ, self.env), \
             patch("ai_compare.requests.post", return_value=_response(payload)) as post:
            self.assertEqual(ai_compare.ask_ai("النص"), "YES|1")
        url = post.call_args.args[0]
        self.assertEqual(url, f"{ai_compare.GEMINI_BASE_URL}/models/{ai_compare.GEMINI_MODEL}:generateContent")
        self.assertNotIn("test-secret-key", url)
        self.assertEqual(post.call_args.kwargs["headers"], {"x-goog-api-key": "test-secret-key"})
        self.assertEqual(post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"], "النص")

    def test_response_schema_requests_structured_json(self):
        schema = {"type": "OBJECT", "properties": {"selection": {"type": "STRING", "enum": ["NO", "1"]}}}
        payload = {"candidates": [{"content": {"parts": [{"text": '{"selection": "1"}'}]}}]}
        with patch.dict(os.environ, self.env), \
             patch("ai_compare.requests.post", return_value=_response(payload)) as post:
            ai_compare.ask_ai("p", response_schema=schema)
        self.assertEqual(post.call_args.kwargs["json"]["generationConfig"],
                         {"responseMimeType": "application/json", "responseSchema": schema})

    def test_no_schema_sends_no_generation_config(self):
        payload = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
        with patch.dict(os.environ, self.env), \
             patch("ai_compare.requests.post", return_value=_response(payload)) as post:
            ai_compare.ask_ai("p")
        self.assertNotIn("generationConfig", post.call_args.kwargs["json"])

    def test_joins_text_parts_and_skips_thoughts(self):
        payload = {"candidates": [{"content": {"parts": [
            {"text": "thinking", "thought": True}, {"text": '{"claims": '}, {"text": "[]}"},
        ]}}]}
        with patch.dict(os.environ, self.env), \
             patch("ai_compare.requests.post", return_value=_response(payload)):
            self.assertEqual(ai_compare.ask_ai("p"), '{"claims": []}')

    def test_missing_key_raises_without_request(self):
        env = {"AI_PROVIDER": "gemini", "GEMINI_API_KEY": ""}
        with patch.dict(os.environ, env), patch("ai_compare.requests.post") as post, \
             self.assertRaises(ValueError):
            ai_compare.ask_ai("p")
        post.assert_not_called()

    def test_blocked_or_empty_response_raises_value_error(self):
        with patch.dict(os.environ, self.env), \
             patch("ai_compare.requests.post", return_value=_response({"promptFeedback": {"blockReason": "OTHER"}})), \
             self.assertRaises(ValueError):
            ai_compare.ask_ai("p")

    def test_http_error_message_does_not_contain_key(self):
        response = _response({})
        response.raise_for_status.side_effect = requests.HTTPError("403 Client Error: Forbidden for url: x")
        with patch.dict(os.environ, self.env), patch("ai_compare.requests.post", return_value=response):
            with self.assertRaises(requests.HTTPError) as caught:
                ai_compare.ask_ai("p")
        self.assertNotIn("test-secret-key", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
