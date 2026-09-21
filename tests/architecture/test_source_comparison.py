"""Validate the evidence produced by the read-only archive comparison tool.

Exact executable matches must survive function renaming and prose edits, while
actual body changes remain distinct. Small idioms are reported rather than
silently excluded. Archive reading must ignore resource-fork metadata and never
extract members into the filesystem.
"""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile


TOOL = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'tools' / 'compare_archive.py'))


class SourceComparisonContracts(unittest.TestCase):
    # Function names and documentation are outside the body fingerprint; changing them is not a rewrite.
    def test_renaming_and_documenting_a_function_preserves_its_executable_match(self):
        original = 'def earlier(value):\n    """Earlier explanation."""\n    return value + 1\n'
        renamed = '# A new comment\ndef later(value):\n    """Different explanation."""\n    return value + 1\n'
        report = TOOL['compare']({'src/new.py': renamed}, {'src/old.py': original})
        self.assertEqual(report['identical_files'], [])
        self.assertEqual(len(report['identical_function_bodies']), 1)
        changed = 'def later(value):\n    return value - 1\n'
        self.assertEqual(TOOL['compare']({'src/new.py': changed}, {'src/old.py': original})['identical_function_bodies'], [])

    # Trivial context-manager cleanup is real overlap even though it does not establish copying.
    def test_short_standard_bodies_are_reported_with_their_size(self):
        source = 'def leave(self):\n    self.close()\n'
        report = TOOL['compare']({'src/new.py': source}, {'src/old.py': source})
        self.assertEqual(len(report['identical_files']), 1)
        self.assertFalse(report['identical_function_bodies'][0]['substantial'])

    # Byte-level equality must preserve newline spelling, not silently normalize CRLF into LF.
    def test_checkout_reader_preserves_line_endings_for_exact_file_comparison(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'src').mkdir()
            (root / 'src' / 'module.py').write_bytes(b'value = 1\r\n')
            source = TOOL['checkout_sources'](root)
            report = TOOL['compare'](source, {'src/module.py': 'value = 1\n'})
            self.assertEqual(report['identical_files'], [])

    # Resource-fork metadata is not Python source and must not enter parsing or be extracted.
    def test_archive_reader_ignores_metadata_and_reads_sources_in_memory(self):
        with TemporaryDirectory() as folder:
            archive = Path(folder) / 'sample.zip'
            with ZipFile(archive, 'w') as writer:
                writer.writestr('sample/src/component.py', 'value = 1\n')
                writer.writestr('__MACOSX/sample/src/._component.py', b'not source')
                writer.writestr('sample/README.md', 'documentation')
            self.assertEqual(TOOL['archive_sources'](archive), {'src/component.py': 'value = 1\n'})
            self.assertEqual(list(Path(folder).iterdir()), [archive])
