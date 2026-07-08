"""
Extract leaf-node domains from a DDC taxonomy class file (class_0.json … class_9.json).

A node is a LEAF when it has no (non-empty) "children". Leaves carry `name` + `keywords`
(the metadata calls keywords the "prompt seeds") and are the domains we generate sentences for.

Usage (dry count / preview before any API spend):
    python extract_taxonomy.py class_0.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def extract_leaves(node: dict, path: list[str] | None = None):
    """Yield every leaf under `node` as {name, keywords, path, code}.

    `path` is the list of ancestor labels (code where present, else name), so each leaf
    is tagged with its full domain path. The root (which has children) is never emitted.
    """
    if path is None:
        path = []
    children = node.get("children")
    if not children:
        yield {
            "name": node.get("name", ""),
            "keywords": node.get("keywords", []),
            "path": path,
            "code": node.get("code"),
        }
        return
    label = node.get("code") or node.get("name") or ""
    next_path = path + [label] if label else path
    for child in children:
        yield from extract_leaves(child, next_path)


def leaves_from_file(file_path: str | Path) -> list[dict]:
    """Load a class JSON file and return its list of leaf domains."""
    data = json.loads(Path(file_path).read_text(encoding="utf-8"))
    root = data.get("root", data)
    return list(extract_leaves(root))


def division_code(path: list[str]) -> str:
    """The DDC division code for a leaf — the 2-digit code in its path (e.g. '00')."""
    for p in path:
        if isinstance(p, str) and len(p) == 2 and p.isdigit():
            return p
    return path[0] if path else ""


def domain_path_str(path: list[str], name: str) -> str:
    return " > ".join([*(str(p) for p in path), name])


def main() -> None:
    file_path = sys.argv[1] if len(sys.argv) > 1 else "class_0.json"
    leaves = leaves_from_file(file_path)
    print(f"{file_path}: {len(leaves)} leaf domains")
    print("\nFirst few:")
    for leaf in leaves[:5]:
        print(f"  - {domain_path_str(leaf['path'], leaf['name'])}")
        print(f"      ddc={division_code(leaf['path'])}  keywords: {', '.join(leaf['keywords'])}")
    if len(leaves) > 5:
        print(f"  … and {len(leaves) - 5} more")


if __name__ == "__main__":
    main()
