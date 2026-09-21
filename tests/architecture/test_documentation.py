"""Keep the documentation map navigable as implementation files move."""

from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


class DocumentationTests(unittest.TestCase):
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
