"""THIRD_PARTY.md の、Rust のクレートの一覧を作り直す。

使い方: uv run --no-project --python 3.12 tools/licenses.py [--check]
"""
import collections
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
path = root / "THIRD_PARTY.md"
MARK = "<!-- tools/licenses.py が作る部分 -->\n"
tree = ["cargo", "tree", "-p", "basalt-cli", "-e", "normal", "--target", "all", "--locked", "--prefix", "none", "--format", "{p}|{l}"]
out = subprocess.run(tree, cwd=root, check=True, capture_output=True, encoding="utf8").stdout
groups = collections.defaultdict(set)
for line in out.splitlines():
    crate, license = line.removesuffix(" (*)").rsplit("|", 1)
    name, version = crate.split()[:2]
    if name.startswith("basalt-"):
        continue
    if not license:
        sys.exit(f"{crate} のライセンスが分かりません")
    # 「A/B」は「A OR B」の古い書き方
    terms = license.replace(" / ", "/").replace("/", " OR ")
    if " AND " not in terms:
        terms = " OR ".join(sorted(terms.split(" OR ")))
    groups[terms].add(f"{name} {version.removeprefix('v')}")
rows = [f"| {k} | {', '.join(sorted(v))} |" for k, v in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0]))]
table = "\n".join(["| ライセンス | クレート |", "|---|---|", *rows]) + "\n"
text = path.read_text(encoding="utf8")
new = text.split(MARK)[0] + MARK + table
if "--check" in sys.argv:
    sys.exit(None if new == text else "THIRD_PARTY.md が古くなっています")
path.write_text(new, encoding="utf8", newline="\n")
print(f"{sum(map(len, groups.values()))} 個のクレート、{len(groups)} 種類のライセンス")
