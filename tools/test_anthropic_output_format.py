"""CPU tests for 09-anthropic-output-format-not-strict. Run with the V4.1 venv python:

    CUDA_VISIBLE_DEVICES= MODEL=<checkpoint dir> .venv/bin/python -I tools/test_anthropic_output_format.py

MODEL adds the checks against DeepSeek's own encoder (it reads the checkpoint's tokenizer); without it they are skipped.
"""

import os
import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

# The shape of the schema Claude Code's goal check (a Stop hook evaluator) asks for: one property optional.
OPTIONAL = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["ok"],
}


class _FakeChat:
    supports_inline_system = False

    def __init__(self):
        self.tokenizer_manager = SimpleNamespace(tokenizer=SimpleNamespace(chat_template=None))

    def supports_native_reasoning_history(self):
        return False

    def apply_reasoning_enabled(self, chat_request, enabled):
        pass

    def wrap_reasoning_history(self, text):
        return text


def _convert(schema):
    request = AnthropicMessagesRequest.model_validate(
        {
            "model": "deepseek-v4.1-flash-1017",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Is the goal met?"}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
    )
    return AnthropicServing(_FakeChat())._convert_to_chat_completion_request(request)


def _wire_response_format(chat_request):
    # What serving_deepseek_recipe hands the encoder.
    return chat_request.model_dump(exclude_unset=True, by_alias=True, mode="json")["response_format"]


class TestConversion(unittest.TestCase):
    def test_format_is_not_strict(self):
        converted = _convert(OPTIONAL)
        self.assertEqual(converted.response_format.type, "json_schema")
        self.assertIsNone(converted.response_format.json_schema.strict)
        self.assertNotIn("strict", _wire_response_format(converted)["json_schema"])

    def test_schema_still_constrains_the_output(self):
        import json

        converted = _convert(OPTIONAL)
        # The DeepSeek adapter does not render response_format, and a renderer that does still gets the constraint.
        for renders in (False, True):
            with self.subTest(renderer_handles_response_format=renders):
                params = converted.to_sampling_params([], {}, renderer_handles_response_format=renders)
                self.assertEqual(json.loads(params["json_schema"]), OPTIONAL)


@unittest.skipUnless(os.environ.get("MODEL"), "MODEL (the checkpoint dir) not set")
class TestDeepSeekEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

        cls.recipe = DeepSeekRecipe.from_hf_tokenizer("dsv41", AutoTokenizer.from_pretrained(os.environ["MODEL"]))

    def _encode(self, response_format):
        body = {
            "messages": [{"role": "user", "content": "Is the goal met?"}],
            "thinking": False,
            "response_format": response_format,
        }
        return self.recipe.encode(body, task=None, effort_budget=None, image_urls=[])

    def test_converted_request_encodes(self):
        self.assertTrue(self._encode(_wire_response_format(_convert(OPTIONAL))))

    def test_strict_form_is_what_failed(self):
        # The request as SGLang built it before this patch: the encoder's strict check refuses it.
        strict = {"type": "json_schema", "json_schema": {"name": "response", "schema": OPTIONAL, "strict": True}}
        with self.assertRaisesRegex(ValueError, "Required properties must match all properties"):
            self._encode(strict)


if __name__ == "__main__":
    unittest.main(verbosity=2)
