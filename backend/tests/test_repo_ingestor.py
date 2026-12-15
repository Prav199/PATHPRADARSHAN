import tempfile
import unittest
from pathlib import Path

from app.services.repo_ingestor import crawl_and_parse_repo


class RepositoryIngestorTests(unittest.TestCase):
    def test_crawls_supported_sources_and_prunes_ignored_directories(self) -> None:
        with tempfile.TemporaryDirectory() as repo_path:
            root = Path(repo_path)
            source_file = root / "src" / "module.py"
            ignored_file = root / "node_modules" / "generated.py"
            source_file.parent.mkdir()
            ignored_file.parent.mkdir()
            source_file.write_text("def useful():\n    return 1\n", encoding="utf-8")
            ignored_file.write_text(
                "def generated():\n    return 2\n", encoding="utf-8"
            )

            chunks = crawl_and_parse_repo(repo_path)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["file_path"], "src/module.py")
        self.assertEqual(chunks[0]["symbol_name"], "useful")

    def test_rejects_missing_or_non_directory_roots(self) -> None:
        with tempfile.TemporaryDirectory() as parent:
            file_path = Path(parent) / "not-a-directory.py"
            file_path.write_text("", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                crawl_and_parse_repo(str(file_path) + ".missing")
            with self.assertRaises(NotADirectoryError):
                crawl_and_parse_repo(str(file_path))
