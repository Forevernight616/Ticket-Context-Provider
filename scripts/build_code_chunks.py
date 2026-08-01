"""
build_code_chunks.py — structure-aware Python chunking for any repo.

Fixes over the original:
  1. No hardcoded file list — walks the entire repo for .py files.
  2. Captures module-level assignments, constants, and __all__.
  3. Captures imports so the agent can trace the dependency graph.
  4. Splits large class chunks so they don't flood retrieval context.
  5. Records cross-references (calls made, names referenced) per chunk.
  6. Handles nested functions and inner classes.
  7. Skips vendored / test / hidden directories by default.

Usage:
  python build_code_chunks.py /path/to/repo                    # -> data/code_chunks.json
  python build_code_chunks.py /path/to/repo -o chunks.json     # custom output
  python build_code_chunks.py /path/to/repo --include-tests     # include test dirs
"""

import ast
import argparse
import json
import sys
from pathlib import Path

# Directories to skip by default — vendored deps, tests, hidden dirs, caches.
SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".nox",
    "node_modules",
    ".eggs",
    "*.egg-info",
    "venv",
    ".venv",
    "env",
    ".env",
    "vendor",
    "vendored",
    "third_party",
    "site-packages",
    ".sql",
    "poetry.lock",
    "LICENSE",
    "log",
}

TEST_DIRS = {"test", "tests", "testing", "test_suite"}

# If a class body exceeds this many lines, don't store the whole-class
# chunk — individual method chunks are enough.
MAX_CLASS_CHUNK_LINES = 120


def collect_py_files(repo: Path, include_tests: bool) -> list[Path]:
    """Walk the repo and yield all .py files, skipping irrelevant dirs."""
    py_files = []
    for path in sorted(repo.rglob("*.py")):
        parts = set(path.relative_to(repo).parts)
        if parts & SKIP_DIRS:
            continue
        if not include_tests and parts & TEST_DIRS:
            continue
        py_files.append(path)
    return py_files


def extract_imports(tree: ast.Module) -> list[str]:
    """Pull every imported module/name so the agent can trace dependencies."""
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports.append(f"{module}.{alias.name}")
    return imports


def extract_references(node: ast.AST) -> list[str]:
    """Collect names and attributes referenced inside a node.

    This gives a rough "calls / uses" list so the agent can follow
    cross-references without extra searches.
    """
    refs = set()
    for child in ast.walk(node):
        # function/method calls: foo(), self.foo(), module.bar()
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                refs.add(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                refs.add(child.func.attr)
        # attribute access: self.headers, request.body
        elif isinstance(child, ast.Attribute):
            refs.add(child.attr)
    return sorted(refs)


def make_chunk(
    lines: list[str],
    file_rel: str,
    node: ast.AST,
    kind: str,
    symbol: str,
    parent_class: str | None = None,
) -> dict:
    start = node.lineno
    end = getattr(node, "end_lineno", start)
    text = "\n".join(lines[start - 1 : end])

    chunk = {
        "id": f"{file_rel}:{symbol}:{start}",
        "file": file_rel,
        "symbol": symbol,
        "kind": kind,
        "start_line": start,
        "end_line": end,
        "text": text,
        "references": extract_references(node),
    }
    if parent_class:
        chunk["parent_class"] = parent_class

    # For classes, record base classes so the agent knows inheritance.
    if isinstance(node, ast.ClassDef):
        bases = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                bases.append(ast.unparse(base))
        if bases:
            chunk["bases"] = bases

    return chunk


def extract_body_nodes(
    body: list[ast.stmt],
    lines: list[str],
    file_rel: str,
    parent_class: str | None = None,
) -> list[dict]:
    """Recursively extract chunks from a list of AST body statements."""
    chunks = []

    for node in body:
        # --- Functions (top-level or nested) ---
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbol = f"{parent_class}.{node.name}" if parent_class else node.name
            kind = "method" if parent_class else "function"
            chunks.append(make_chunk(lines, file_rel, node, kind, symbol, parent_class))

            # Nested functions / inner classes inside this function.
            nested = extract_body_nodes(node.body, lines, file_rel, parent_class=None)
            for nc in nested:
                nc["defined_inside"] = symbol
            chunks.extend(nested)

        # --- Classes ---
        elif isinstance(node, ast.ClassDef):
            class_name = f"{parent_class}.{node.name}" if parent_class else node.name
            class_lines = getattr(node, "end_lineno", node.lineno) - node.lineno + 1

            # Only store the whole-class chunk if it's not enormous.
            if class_lines <= MAX_CLASS_CHUNK_LINES:
                chunks.append(
                    make_chunk(lines, file_rel, node, "class", class_name, parent_class)
                )

            # Always store individual methods / nested classes.
            chunks.extend(
                extract_body_nodes(node.body, lines, file_rel, parent_class=class_name)
            )

        # --- Module-level assignments (constants, config, __all__) ---
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = []
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        targets.append(t.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                targets.append(node.target.id)

            if not targets:
                continue

            # Only capture meaningful assignments (skip throwaway lines).
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            length = end - start + 1
            if length < 1:
                continue

            symbol = ", ".join(targets)
            text = "\n".join(lines[start - 1 : end])
            chunks.append(
                {
                    "id": f"{file_rel}:{symbol}:{start}",
                    "file": file_rel,
                    "symbol": symbol,
                    "kind": "assignment",
                    "start_line": start,
                    "end_line": end,
                    "text": text,
                    "references": extract_references(node),
                }
            )

    return chunks


def chunk_file(path: Path, repo: Path) -> list[dict]:
    """Parse one .py file and return all its chunks."""
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
    except SyntaxError as e:
        print(f"  [skip] {path.relative_to(repo)}: syntax error ({e})")
        return []

    lines = source.splitlines()
    file_rel = str(path.relative_to(repo))
    file_imports = extract_imports(tree)

    chunks = extract_body_nodes(tree.body, lines, file_rel)

    # Attach file-level imports to every chunk from this file so the
    # agent always sees what the module depends on.
    for chunk in chunks:
        chunk["file_imports"] = file_imports

    return chunks


def main():
    parser = argparse.ArgumentParser(
        description="Structure-aware Python chunker for any repo."
    )
    parser.add_argument("repo", type=Path, help="Path to the repository root")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: data/code_chunks.json)",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Include test directories in chunking",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    if not repo.is_dir():
        print(f"Error: {repo} is not a directory", file=sys.stderr)
        sys.exit(1)

    output = args.output or (Path("data") / "code_chunks.json")

    py_files = collect_py_files(repo, args.include_tests)
    print(f"Found {len(py_files)} Python files in {repo}")

    all_chunks = []
    for path in py_files:
        file_chunks = chunk_file(path, repo)
        if file_chunks:
            all_chunks.extend(file_chunks)
            print(f"  {path.relative_to(repo)}: {len(file_chunks)} chunks")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(all_chunks, indent=2))
    print(f"\nWrote {len(all_chunks)} chunks to {output}")


if __name__ == "__main__":
    main()
