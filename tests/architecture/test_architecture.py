"""Executable dependency and public-facade constraints. Recursive import analysis catches
cross-provider coupling and inverted layer dependencies; subprocess checks guard minimal
imports without optional packages.
"""

import ast
from importlib.util import resolve_name
import inspect
from pathlib import Path
import subprocess
import sys
import unittest

import llms2jev


class ArchitectureTests(unittest.TestCase):
    # The root facade is a deliberate public contract with neither missing exports nor duplicate
    # declarations.
    def test_public_runtime_and_decision_exports_are_available(self):
        expected = {
            "Answer", "AsyncBinaryRuntime", "BinaryRuntime", "BinaryScores", "CandidateProbe",
            "ChatMessage", "ChatPrompt", "Choice", "ChoiceAnswer", "StructuredProbeEncoder",
            "JSONContent", "JSONValue", "JevRequest", "JevResponse", "LLM2Jev",
            "Noul", "NoulAnswer", "DistributionPolicy", "ProbeEncoder", "Score", "ScoreAnswer",
            "OllamaRuntime", "AsyncOllamaRuntime", "OllamaScoringError", "State", "TransformersRuntime", "Usage",
            "RelativeSupport",
        }
        self.assertTrue(expected <= set(llms2jev.__all__))
        for name in llms2jev.__all__:
            self.assertTrue(hasattr(llms2jev, name), name)
        self.assertEqual(len(llms2jev.__all__), len(set(llms2jev.__all__)))

    # Completed migrations must not leave obsolete modules or injection keywords as a parallel
    # architecture.
    def test_removed_names_and_modules_are_not_compatibility_aliases(self):
        root = Path(llms2jev.__file__).resolve().parent
        for name in ('BinaryBackend', 'AsyncBinaryBackend', 'BinaryBackendOutput',
                     'OllamaBackend', 'AsyncOllamaBackend', 'TransformersBackend',
                     'BinaryQuestion', 'DefaultPromptRenderer', 'normalize_l1',
                     'compile_binary_questions', 'assemble_response', 'serialize_content',
                     'Normalizer', 'PromptRenderer'):
            self.assertFalse(hasattr(llms2jev, name), name)
        for path in ('backend', 'inference/execution', 'transport/application.py', 'server.py',
                     'inference/prompt.py', 'inference/normalization.py', 'inference/assembler.py',
                     'inference/compilation/binary.py'):
            self.assertFalse((root / path).exists(), path)
        for service in (llms2jev.LLM2Jev, llms2jev.AsyncLLM2Jev):
            parameters = inspect.signature(service).parameters
            self.assertIn('runtime', parameters)
            self.assertNotIn('backend', parameters)
            self.assertEqual(parameters['runtime'].kind, inspect.Parameter.KEYWORD_ONLY)

    # A minimal interpreter should import domain APIs without tensor, HTTP, or server
    # dependencies.
    def test_core_import_does_not_load_optional_runtime_packages(self):
        source_root = str(Path(llms2jev.__file__).resolve().parent.parent)
        script = (
            "import sys; sys.path.insert(0, sys.argv[1]); import llms2jev; "
            "assert not {'torch', 'transformers', 'fastapi', 'httpx'} & set(sys.modules)"
        )
        subprocess.run([sys.executable, '-S', '-c', script, source_root], check=True, capture_output=True)

    # Recursive import guards prevent runtime-to-inference coupling and cross-provider
    # implementation dependencies.
    def test_dependency_direction_in_every_subpackage(self):
        root = Path(llms2jev.__file__).resolve().parent
        allowed = {
            'core': {'core', 'utils'},
            'utils': {'utils', 'core'},
            'contracts': {'core', 'utils'},
            'inference': {'inference', 'contracts', 'core', 'utils'},
            'runtime': {'runtime', 'contracts', 'core', 'utils'},
            'application': {'application', 'inference', 'contracts', 'core', 'utils'},
            'transport': {'transport', 'application', 'contracts', 'core'},
            'serving': {'serving', 'transport', 'application', 'runtime', 'contracts'},
        }
        for path in root.rglob('*.py'):
            relative = path.relative_to(root).with_suffix('')
            owner = relative.parts[0]
            if owner == '__init__':
                continue  # The deliberate public facade composes all layers.
            package = '.'.join(('llms2jev', *relative.parts[:-1]))
            for target in imported_modules(path.read_text(), package):
                if not target.startswith('llms2jev'):
                    continue
                with self.subTest(path=relative, target=target):
                    self.assertNotEqual(target, 'llms2jev', 'Internals must not import the root facade')
                    self.assertIn(target.split('.')[1], allowed[owner])
                    if owner == 'utils' and target.startswith('llms2jev.core'):
                        self.assertEqual(target, 'llms2jev.core.types')
                    if relative.parts[:2] == ('inference', 'compilation'):
                        if target.startswith('llms2jev.inference'):
                            self.assertTrue(target.startswith('llms2jev.inference.compilation.'))
                    if relative.parts == ('transport', 'parsing'):
                        self.assertTrue(target.startswith('llms2jev.core.'))
                    if relative.parts[:2] in (('runtime', 'ollama'), ('runtime', 'transformers')):
                        provider = 'llms2jev.' + '.'.join(relative.parts[:2])
                        if target.startswith('llms2jev.runtime.'):
                            self.assertTrue(
                                target.startswith(provider + '.') or target == 'llms2jev.runtime.lifecycle',
                                'Providers may share lifecycle but must not import each other',
                            )

    # The dependency scanner must resolve all supported import forms before its architecture
    # verdict is trusted.
    def test_import_inspection_handles_absolute_relative_and_from_package(self):
        source = 'import llms2jev.runtime\nfrom .. import inference\nfrom ..core import types\n'
        self.assertEqual(set(imported_modules(source, 'llms2jev.runtime')), {
            'llms2jev.runtime', 'llms2jev.inference', 'llms2jev.core',
        })


# Resolve absolute and relative imports recursively so architecture assertions include nested
# provider modules.
def imported_modules(source, package):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name('.' * node.level + (node.module or ''), package) if node.level else node.module
            if node.module is None:
                yield from (base + '.' + alias.name for alias in node.names)
            else:
                yield base
