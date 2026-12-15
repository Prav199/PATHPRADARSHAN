from pathlib import Path
from typing import Any

from tree_sitter_language_pack import get_parser

from app.config import settings


TARGET_NODE_TYPES: dict[str, frozenset[str]] = {
    "java": frozenset(
        {
            "class_declaration",
            "constructor_declaration",
            "method_declaration",
        }
    ),
    "javascript": frozenset(
        {
            "arrow_function",
            "class_declaration",
            "function_declaration",
            "method_definition",
        }
    ),
    "python": frozenset({"class_definition", "function_definition"}),
    "tsx": frozenset(
        {
            "arrow_function",
            "class_declaration",
            "function_declaration",
            "method_definition",
        }
    ),
    "typescript": frozenset(
        {
            "arrow_function",
            "class_declaration",
            "function_declaration",
            "method_definition",
        }
    ),
}


def _symbol_name(node: Any, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8")

    parent = node.parent
    if parent is not None and parent.type == "variable_declarator":
        variable_name = parent.child_by_field_name("name")
        if variable_name is not None:
            return source_bytes[
                variable_name.start_byte : variable_name.end_byte
            ].decode("utf-8")

    return "anonymous"


def _source_node(node: Any) -> Any:
    parent = node.parent
    if parent is None:
        return node

    if parent.type == "decorated_definition":
        return parent

    if parent.type == "variable_declarator":
        declaration = parent.parent
        if declaration is not None and declaration.type in {
            "lexical_declaration",
            "variable_declaration",
        }:
            return declaration

    if parent.type == "export_statement":
        return parent

    return node


def parse_file_to_chunks(
    file_path: str, source_code: str
) -> list[dict[str, Any]]:
    """Extract complete function, method, and class AST nodes from one file."""
    language = settings.SUPPORTED_EXTENSIONS.get(Path(file_path).suffix.lower())
    if language is None:
        return []

    source_bytes = source_code.encode("utf-8")
    tree = get_parser(language).parse(source_bytes)
    target_types = TARGET_NODE_TYPES[language]
    chunks: list[dict[str, Any]] = []
    pending = [tree.root_node]

    while pending:
        node = pending.pop()
        if node.type in target_types:
            source_node = _source_node(node)
            code = source_bytes[
                source_node.start_byte : source_node.end_byte
            ].decode("utf-8").strip()
            chunks.append(
                {
                    "file_path": file_path.replace("\\", "/"),
                    "symbol_name": _symbol_name(node, source_bytes),
                    "node_type": node.type,
                    "start_line": source_node.start_point[0] + 1,
                    "end_line": source_node.end_point[0] + 1,
                    "code": code,
                }
            )
        pending.extend(reversed(node.children))

    return chunks
