import unittest

from app.core.parser import parse_file_to_chunks


class ParserTests(unittest.TestCase):
    def test_extracts_class_methods_and_named_arrow_functions(self) -> None:
        source = (
            "class TaxCalculator {\n"
            "  calculate(amount) {\n"
            "    return amount * 0.1;\n"
            "  }\n"
            "}\n"
            "const estimateTax = (amount) => amount * 0.1;\n"
        )

        chunks = parse_file_to_chunks("src/tax.ts", source)
        symbols = {(chunk["symbol_name"], chunk["node_type"]) for chunk in chunks}

        self.assertIn(("TaxCalculator", "class_declaration"), symbols)
        self.assertIn(("calculate", "method_definition"), symbols)
        self.assertIn(("estimateTax", "arrow_function"), symbols)
        arrow = next(chunk for chunk in chunks if chunk["symbol_name"] == "estimateTax")
        self.assertIn("const estimateTax", arrow["code"])
        self.assertTrue(all(chunk["file_path"] == "src/tax.ts" for chunk in chunks))
        self.assertTrue(all(chunk["start_line"] >= 1 for chunk in chunks))
        self.assertTrue(all(chunk["end_line"] >= chunk["start_line"] for chunk in chunks))

    def test_extracts_python_nodes_and_preserves_exact_source_lines(self) -> None:
        source = (
            "class Example:\n"
            "    @property\n"
            "    def run(self):\n"
            "        return '✓'\n"
        )

        chunks = parse_file_to_chunks(r"src\example.py", source)

        method = next(chunk for chunk in chunks if chunk["symbol_name"] == "run")
        self.assertEqual(method["file_path"], "src/example.py")
        self.assertEqual((method["start_line"], method["end_line"]), (2, 4))
        self.assertTrue(method["code"].startswith("@property"))
        self.assertIn("return '✓'", method["code"])

    def test_unsupported_file_extensions_return_no_chunks(self) -> None:
        self.assertEqual(parse_file_to_chunks("README.md", "# Not source"), [])
