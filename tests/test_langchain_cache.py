import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.outputs.generation import Generation

from upstash_semantic_cache import SemanticCache


class TestLangChainCache(unittest.TestCase):
    def setUp(self):
        with patch("upstash_semantic_cache.semantic_cache.Index") as index:
            self.cache = SemanticCache("url", "token", namespace="support")
        self.index = index.return_value

    def test_same_prompt_can_coexist_across_models(self):
        prompt = "Refund window?"
        self.cache.update(prompt, "model=A", [Generation(text="30 days")])
        self.cache.update(prompt, "model=B", [Generation(text="14 days")])
        self.cache.update(prompt, "model=A", [Generation(text="28 days")])

        first, other, latest = [
            call.args[0][0] for call in self.index.upsert.call_args_list
        ]
        self.assertNotEqual(first[0], other[0])
        self.assertEqual(first[0], latest[0])
        self.assertEqual(first[1], prompt)
        self.assertEqual(other[1], prompt)
        self.assertNotEqual(first[2]["llm_hash"], other[2]["llm_hash"])
        self.cache.delete(prompt, llm_string="model=A")
        self.index.delete.assert_called_once_with([first[0]], namespace="support")

    def test_filter_by_model_before_finding_the_nearest_prompt(self):
        settings = "model='A', temperature=0"
        answer = [Generation(text="30 days")]
        self.cache.update("Refund window?", settings, answer)
        entry = self.index.upsert.call_args.args[0][0]
        digest = sha256(settings.encode()).hexdigest()
        self.assertEqual(entry[2]["llm_hash"], digest)
        self.index.query.return_value = [SimpleNamespace(score=0.95, metadata=entry[2])]

        self.assertEqual(self.cache.lookup("How long for refunds?", settings), answer)
        self.index.query.assert_called_once_with(
            data="How long for refunds?",
            top_k=1,
            include_metadata=True,
            namespace="support",
            filter=f"llm_hash = '{digest}'",
        )
        self.index.query.return_value = []
        self.assertIsNone(self.cache.lookup("Refund window?", "model=B"))
        self.assertNotEqual(
            self.index.query.call_args.kwargs["filter"], f"llm_hash = '{digest}'"
        )

    def test_unscoped_entries_remain_separate_even_from_empty_settings(self):
        self.cache.update("hello", result=[Generation(text="hi")])
        entry = self.index.upsert.call_args.args[0][0]
        self.assertEqual(entry[0], sha256(b"hello").hexdigest())
        self.assertNotIn("llm_hash", entry[2])
        self.index.query.return_value = [SimpleNamespace(score=1.0, metadata=entry[2])]
        self.assertEqual(self.cache.lookup("hello"), [Generation(text="hi")])
        self.assertEqual(
            self.index.query.call_args.kwargs["filter"], "HAS NOT FIELD llm_hash"
        )

        self.index.query.return_value = []
        self.assertIsNone(self.cache.lookup("hello", ""))
        self.assertNotEqual(
            self.index.query.call_args.kwargs["filter"], "HAS NOT FIELD llm_hash"
        )
        self.assertIsNone(self.cache.get("hello"))
        self.assertEqual(
            self.index.query.call_args.kwargs["filter"], "HAS NOT FIELD llm_hash"
        )
