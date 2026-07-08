import json
from pathlib import Path

def extract_leaves(node, path=None):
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

def main():
    data = json.loads(Path("jio.json").read_text(encoding="utf-8"))
    root = data.get("root", data)
    children = root.get("children", [])
    print(f"Total categories under root: {len(children)}")
    total_leaves = 0
    for child in children:
        leaves = list(extract_leaves(child, [root.get("code") or root.get("name") or ""]))
        print(f"Category {child.get('code', 'N/A')} - {child.get('name')}: {len(leaves)} leaves")
        total_leaves += len(leaves)
    print(f"Total leaf nodes: {total_leaves}")

if __name__ == "__main__":
    main()
