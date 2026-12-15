import sys
import tempfile
import unittest
from types import ModuleType
from unittest.mock import patch

import numpy as np

try:
    import sentence_transformers
except ModuleNotFoundError:
    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = object
    sys.modules["sentence_transformers"] = sentence_transformers

from qdrant_client import QdrantClient

from app.core import hybrid_search


class FakeEmbedder:
    def __init__(self, _model_name: str):
        pass

    @staticmethod
    def get_sentence_embedding_dimension() -> int:
        return 3

    @staticmethod
    def encode(texts, show_progress_bar: bool = False):
        del show_progress_bar
        if isinstance(texts, str):
            return np.array([1.0, 0.0, 0.0])
        return np.array([[1.0, 0.0, 0.0] for _ in texts])


class HybridSearchTests(unittest.TestCase):
    def test_tokenizer_splits_camel_case_and_snake_case(self) -> None:
        tokens = hybrid_search.HybridSearchEngine.tokenize_code(
            "calcTaxV2 user_id HTTPResponse"
        )

        self.assertIn("calctaxv2", tokens)
        self.assertIn("calc", tokens)
        self.assertIn("tax", tokens)
        self.assertIn("v2", tokens)
        self.assertIn("user_id", tokens)
        self.assertIn("user", tokens)
        self.assertIn("id", tokens)
        self.assertIn("http", tokens)
        self.assertIn("response", tokens)

    def test_bm25_hydrates_from_persistent_qdrant_payloads(self) -> None:
        chunks = [
            {
                "file_path": "src/ordinary.py",
                "symbol_name": "Ordinary",
                "node_type": "class",
                "start_line": 1,
                "end_line": 3,
                "code": "class Ordinary: pass",
            },
            {
                "file_path": "src/common.py",
                "symbol_name": "Common",
                "node_type": "class",
                "start_line": 1,
                "end_line": 3,
                "code": "class Common: pass",
            },
            {
                "file_path": "src/rare.py",
                "symbol_name": "RareTarget",
                "node_type": "function",
                "start_line": 1,
                "end_line": 2,
                "code": "def rareMethod(): pass",
            },
        ]
        with tempfile.TemporaryDirectory() as qdrant_path:
            client = QdrantClient(path=qdrant_path)
            with (
                patch.object(hybrid_search, "QdrantClient", return_value=client),
                patch.object(hybrid_search, "SentenceTransformer", FakeEmbedder),
            ):
                engine = hybrid_search.HybridSearchEngine(
                    collection_name="test_chunks"
                )
                indexed = engine.index_chunks(chunks)
                self.assertEqual(indexed["indexed_count"], len(chunks))
                client.close()

            restored_client = QdrantClient(path=qdrant_path)
            with (
                patch.object(
                    hybrid_search, "QdrantClient", return_value=restored_client
                ),
                patch.object(hybrid_search, "SentenceTransformer", FakeEmbedder),
            ):
                restored = hybrid_search.HybridSearchEngine(
                    collection_name="test_chunks"
                )
                response = restored.search("rareMethod", top_k=2)
                self.assertEqual(response.total_indexed_chunks, 3)
                self.assertEqual(response.results[0].symbol_name, "RareTarget")
                self.assertGreaterEqual(response.latency_ms, 0)
                restored_client.close()


if __name__ == "__main__":
    unittest.main()
