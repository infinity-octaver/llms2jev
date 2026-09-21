"""Documentation integrity checks covering navigation and source explanations. File and
function documentation is a maintained contract so new components cannot silently omit
architecture or invariant descriptions.
"""

import ast
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


class DocumentationTests(unittest.TestCase):
    # Module prose must identify a responsibility boundary, including test and tool packages.
    def test_python_modules_have_architecture_explanations(self):
        root = Path(__file__).resolve().parents[2]
        for directory in ('src', 'tests', 'examples', 'benchmarks', 'tools'):
            for path in (root / directory).rglob('*.py'):
                with self.subTest(module=path.relative_to(root)):
                    explanation = ast.get_docstring(ast.parse(path.read_text()))
                    self.assertIsNotNone(explanation)
                    self.assertGreaterEqual(len(explanation.split()), 20)

    # Check before decorators as well as bare definitions; nested callbacks need contracts too.
    def test_named_functions_have_preceding_contract_comments(self):
        root = Path(__file__).resolve().parents[2]
        for directory in ('src', 'tests', 'examples', 'benchmarks', 'tools'):
            for path in (root / directory).rglob('*.py'):
                source = path.read_text()
                lines = source.splitlines()
                for node in ast.walk(ast.parse(source)):
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    first = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
                    with self.subTest(module=path.relative_to(root), function=node.name, line=first):
                        self.assertGreater(first, 1)
                        self.assertTrue(lines[first - 2].lstrip().startswith('# '))

    # Documentation navigation must remain valid after moving modules or replacing design records.
    def test_relative_documentation_links_resolve(self):
        root = Path(__file__).resolve().parents[2]
        documents = [root / 'README.md', *root.joinpath('docs').rglob('*.md')]
        for document in documents:
            for target in re.findall(r'(?<!!)\[[^\]]+\]\(([^)]+)\)', document.read_text()):
                link = urlsplit(target)
                if link.scheme or not link.path:
                    continue
                with self.subTest(document=document.relative_to(root), target=target):
                    self.assertTrue((document.parent / unquote(link.path)).exists())
