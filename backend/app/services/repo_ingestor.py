import logging
import os
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.parser import parse_file_to_chunks

logger = logging.getLogger(__name__)
MAX_FILE_SIZE_BYTES = 200 * 1024


def crawl_and_parse_repo(repo_root: str) -> list[dict[str, Any]]:
    """Walk a repository and extract AST chunks from supported source files."""
    root_path = Path(repo_root).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Repository path not found: {repo_root}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {repo_root}")

    all_chunks: list[dict[str, Any]] = []

    def report_walk_error(error: OSError) -> None:
        logger.warning("Unable to read repository directory: %s", error)

    for current_root, directories, filenames in os.walk(
        root_path, onerror=report_walk_error, followlinks=False
    ):
        directories[:] = sorted(
            directory
            for directory in directories
            if directory not in settings.IGNORED_DIRS
        )
        for filename in sorted(filenames):
            file_path = Path(current_root) / filename
            if file_path.is_symlink():
                continue
            if file_path.suffix.lower() not in settings.SUPPORTED_EXTENSIONS:
                continue

            try:
                file_size = file_path.stat().st_size
                if file_size > MAX_FILE_SIZE_BYTES:
                    logger.info("Skipping oversized source file: %s", file_path)
                    continue
                source_code = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as error:
                logger.warning("Skipping unreadable source file %s: %s", file_path, error)
                continue

            relative_path = file_path.relative_to(root_path).as_posix()
            all_chunks.extend(parse_file_to_chunks(relative_path, source_code))

    return all_chunks
