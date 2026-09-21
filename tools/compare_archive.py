"""Read-only comparison of a working tree with a supplied source archive.

The report distinguishes byte-identical files, executable function bodies,
shared comment text, and line-level similarity. It does not infer authorship,
license status, or historical direction. Archives are read in memory: member
paths are never extracted, and macOS resource-fork metadata is ignored.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import tokenize
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Tuple
from zipfile import ZipFile


SCOPE = ("src", "tests", "examples", "benchmarks", "tools")


# Limit comparison to Python sources and never execute or extract archive content.
def archive_sources(path: Path) -> Dict[str, str]:
    sources: Dict[str, str] = {}
    with ZipFile(path) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or not member.filename.endswith('.py') or '__MACOSX' in parts:
                continue
            if member.file_size > 2_000_000:
                raise ValueError('source archive contains an oversized Python member')
            name = '/'.join(parts[1:]) if len(parts) > 1 else parts[0]
            sources[name] = archive.read(member).decode('utf-8')
    return sources


# Use repository-relative paths so reports are reproducible without disclosing home directories.
def checkout_sources(root: Path) -> Dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes().decode('utf-8')
        for directory in SCOPE for path in sorted((root / directory).rglob('*.py'))
    }


# Docstrings do not alter execution; strip them recursively before hashing a function body.
class _ExecutableOnly(ast.NodeTransformer):
    # Ignore documentation-only string expressions so executable fingerprints cannot be changed by
    # prose alone.
    def visit_Expr(self, node: ast.Expr):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)


# Keep names and constants in the AST fingerprint; this detects exact bodies, not semantic equivalence.
def body_fingerprints(source: str) -> Iterable[Tuple[str, str, int, int]]:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = ast.Module(body=node.body, type_ignores=[])
        cleaned = _ExecutableOnly().visit(body)
        complexity = sum(1 for _ in ast.walk(cleaned))
        digest = hashlib.sha256(ast.dump(cleaned, include_attributes=False).encode()).hexdigest()
        yield digest, node.name, node.lineno, complexity


# Comments and docstrings are compared separately so prose edits cannot hide body matches.
def prose_fragments(source: str) -> Iterable[str]:
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            phrase = token.string.lstrip('#').strip()
            if len(phrase.split()) >= 8:
                yield phrase
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            description = ast.get_docstring(node)
            if description and len(description.split()) >= 8:
                yield description


# Report exact evidence first; line ratios are descriptive and deliberately have no pass threshold.
def compare(local: Dict[str, str], archived: Dict[str, str]) -> Dict[str, object]:
    identical = []
    bodies: Dict[str, List[Dict[str, object]]] = {}
    archive_prose = set()
    for path, source in archived.items():
        archive_prose.update(prose_fragments(source))
        for digest, name, line, complexity in body_fingerprints(source):
            bodies.setdefault(digest, []).append(dict(path=path, function=name, line=line, nodes=complexity))
    matching_bodies = []
    matching_prose = []
    nearest = []
    for path, source in local.items():
        candidates = []
        for other, reference in archived.items():
            if source.encode() == reference.encode():
                identical.append(dict(local=path, archive=other))
            ratio = SequenceMatcher(None, source.splitlines(), reference.splitlines(), autojunk=False).ratio()
            candidates.append((ratio, other))
        if candidates:
            ratio, closest = max(candidates)
            nearest.append(dict(local=path, archive=closest, line_similarity=round(ratio, 4)))
        for digest, name, line, complexity in body_fingerprints(source):
            if digest in bodies:
                matching_bodies.append(dict(local=path, function=name, line=line, nodes=complexity, substantial=complexity >= 20, archive=bodies[digest]))
        for phrase in prose_fragments(source):
            if phrase in archive_prose:
                matching_prose.append(dict(local=path, text=phrase))
    return dict(
        scope=list(SCOPE), local_python_files=len(local), archive_python_files=len(archived),
        identical_files=identical, identical_function_bodies=matching_bodies,
        identical_prose=matching_prose, nearest_files=sorted(nearest, key=lambda row: row['line_similarity'], reverse=True),
        limitations='Exact-body matching retains identifiers and constants; it is not a semantic or provenance analysis. All bodies are reported; substantial marks bodies with at least 20 AST nodes. Prose matching requires at least eight words.',
    )


# Emit machine-readable results to a requested file or stdout without modifying the compared tree.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    options = parser.parse_args()
    report = compare(checkout_sources(options.root), archive_sources(options.archive))
    report['archive_name'] = options.archive.name
    report['archive_sha256'] = hashlib.sha256(options.archive.read_bytes()).hexdigest()
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    if options.output:
        options.output.write_text(rendered, encoding='utf-8')
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
