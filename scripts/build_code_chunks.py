"""
build_code_chunks.py — turn the frozen repo snapshot into retrievable chunks.

We chunk at the function/class level (not fixed character windows) because
that's the whole point of "structure-aware chunking" from the RAG lab: a
question about `rebuild_auth` should retrieve the whole function, not half
of it glued to unrelated code above/below.

Run once: python scripts/build_code_chunks.py
Produces: data/code_chunks.json
"""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "repo_snapshot" / "src" / "requests"
OUT = ROOT / "data" / "code_chunks.json"

# Keep the snapshot small and relevant on purpose (scope decision: we only
# index the modules our handmade tickets actually touch, not the whole repo).
INCLUDED_FILES = [
    "sessions.py",
    "models.py",
    "adapters.py",
    "exceptions.py",
    "structures.py",
    "cookies.py",
    "auth.py",
    "utils.py",
]


def chunk_file(path: Path) -> list[dict]:
    source = path.read_text()
    tree = ast.parse(source)
    lines = source.splitlines()
    chunks = []

    def add_chunk(node, kind):
        start = node.lineno
        end = getattr(node, "end_lineno", start)
        text = "\n".join(lines[start - 1 : end])
        chunks.append(
            {
                "id": f"{path.name}:{node.name}:{start}",
                "file": path.name,
                "symbol": node.name,
                "kind": kind,
                "start_line": start,
                "end_line": end,
                "text": text,
            }
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add_chunk(node, "function")
        elif isinstance(node, ast.ClassDef):
            # Whole class as one chunk (keeps small classes intact), plus
            # each method as its own chunk (so a question about one method
            # doesn't retrieve an entire large class body).
            add_chunk(node, "class")
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = sub.lineno
                    end = getattr(sub, "end_lineno", start)
                    text = "\n".join(lines[start - 1 : end])
                    chunks.append(
                        {
                            "id": f"{path.name}:{node.name}.{sub.name}:{start}",
                            "file": path.name,
                            "symbol": f"{node.name}.{sub.name}",
                            "kind": "method",
                            "start_line": start,
                            "end_line": end,
                            "text": text,
                        }
                    )
    return chunks


def main():
    all_chunks = []
    for fname in INCLUDED_FILES:
        path = REPO / fname
        if not path.exists():
            print(f"  [skip] {fname} not found")
            continue
        file_chunks = chunk_file(path)
        all_chunks.extend(file_chunks)
        print(f"  {fname}: {len(file_chunks)} chunks")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(all_chunks, indent=2))
    print(f"Wrote {len(all_chunks)} chunks to {OUT}")


if __name__ == "__main__":
    main()
