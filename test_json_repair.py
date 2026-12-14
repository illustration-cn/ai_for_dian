from __future__ import annotations

import json
import unittest

from pydantic import BaseModel

from adarubric.llm.json_extract import (
    extract_json_substring,
    repair_json_substring,
)
from adarubric.llm.openai_client import OpenAIClient


class _Reply(BaseModel):
    name: str
    score: int
    confidence: float


class JsonRepairTests(unittest.TestCase):
    def test_extraction_ignores_braces_inside_strings(self) -> None:
        raw = 'prefix {"name":"literal } brace","score":4,"confidence":0.8} suffix'
        self.assertEqual(json.loads(extract_json_substring(raw))["score"], 4)

    def test_repairs_missing_comma_and_bare_key(self) -> None:
        raw = '{"name":"A","score":4 confidence:0.75}'
        repaired = repair_json_substring(raw)
        self.assertEqual(
            json.loads(repaired),
            {"name": "A", "score": 4, "confidence": 0.75},
        )

    def test_repairs_truncated_nested_json(self) -> None:
        raw = '{"items":[{"name":"A","score":4}'
        self.assertEqual(
            json.loads(repair_json_substring(raw)),
            {"items": [{"name": "A", "score": 4}]},
        )

    def test_does_not_rewrite_key_like_text_inside_string(self) -> None:
        raw = '{"name":"score 4 confidence: high","score":4,"confidence":0.8}'
        self.assertEqual(json.loads(repair_json_substring(raw))["name"], "score 4 confidence: high")


class StructuredRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_response_is_repaired_without_another_request(self) -> None:
        class Client(OpenAIClient):
            def __init__(self) -> None:
                self.model = "fake"
                self._max_retries = 3
                self.calls = 0

            async def _chat(self, *args: object, **kwargs: object) -> str:
                self.calls += 1
                return '{"name":"A","score":4 confidence:0.75}'

        client = Client()
        result = await client.generate_structured(
            [{"role": "user", "content": "score"}],
            _Reply,
        )
        self.assertEqual(result.score, 4)
        self.assertEqual(client.calls, 1)

    async def test_retry_receives_invalid_json_and_parser_feedback(self) -> None:
        class Client(OpenAIClient):
            def __init__(self) -> None:
                self.model = "fake"
                self._max_retries = 2
                self.requests: list[list[dict[str, str]]] = []

            async def _chat(
                self,
                messages: list[dict[str, str]],
                **kwargs: object,
            ) -> str:
                self.requests.append(messages)
                if len(self.requests) == 1:
                    return '{"name":"A","score":"bad","confidence":0.75}'
                return '{"name":"A","score":4,"confidence":0.75}'

        client = Client()
        result = await client.generate_structured(
            [{"role": "user", "content": "score"}],
            _Reply,
        )
        self.assertEqual(result.score, 4)
        self.assertEqual(len(client.requests), 2)
        self.assertEqual(client.requests[1][-2]["role"], "assistant")
        self.assertIn("Parser error", client.requests[1][-1]["content"])


if __name__ == "__main__":
    unittest.main()
