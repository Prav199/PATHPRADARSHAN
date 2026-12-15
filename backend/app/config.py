import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    GITHUB_TOKEN: str
    WEBHOOK_SECRET: str
    QDRANT_PATH: str
    EMBEDDING_MODEL: str
    LLM_API_KEY: str | None
    IGNORED_DIRS: frozenset[str]
    SUPPORTED_EXTENSIONS: Mapping[str, str]


settings = Settings(
    GITHUB_TOKEN=os.getenv("GITHUB_TOKEN", ""),
    WEBHOOK_SECRET=os.getenv("WEBHOOK_SECRET", ""),
    QDRANT_PATH=os.getenv("QDRANT_PATH", "./qdrant_data"),
    EMBEDDING_MODEL=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
    LLM_API_KEY=os.getenv("LLM_API_KEY"),
    IGNORED_DIRS=frozenset(
        {
            ".git",
            ".next",
            ".venv",
            ".vscode",
            "__pycache__",
            "build",
            "dist",
            "node_modules",
            "target",
            "venv",
        }
    ),
    SUPPORTED_EXTENSIONS=MappingProxyType(
        {
            ".java": "java",
            ".js": "javascript",
            ".jsx": "javascript",
            ".py": "python",
            ".ts": "typescript",
            ".tsx": "tsx",
        }
    ),
)
