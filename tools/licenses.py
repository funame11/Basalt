"""THIRD_PARTY.md の、Rust のクレートの一覧を作り直す。

使い方: uv run --no-project --python 3.12 tools/licenses.py [--check]
--texts ファイル を付けると、配布物に入れる、ライセンスの全文をまとめたファイルを作る。
"""
import collections
import json
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
path = root / "THIRD_PARTY.md"
MARK = "<!-- tools/licenses.py が作る部分 -->\n"
tree = ["cargo", "tree", "-p", "basalt-cli", "-e", "normal", "--target", "all", "--locked", "--prefix", "none", "--format", "{p}|{l}"]
out = subprocess.run(tree, cwd=root, check=True, capture_output=True, encoding="utf8").stdout
groups = collections.defaultdict(set)
used = set()
for line in out.splitlines():
    crate, license = line.removesuffix(" (*)").rsplit("|", 1)
    name, version = crate.split()[:2]
    if name.startswith("basalt-"):
        continue
    used.add((name, version.removeprefix("v")))
    if not license:
        sys.exit(f"{crate} のライセンスが分かりません")
    # 「A/B」は「A OR B」の古い書き方
    terms = license.replace(" / ", "/").replace("/", " OR ")
    if " AND " not in terms:
        terms = " OR ".join(sorted(terms.split(" OR ")))
    groups[terms].add(f"{name} {version.removeprefix('v')}")
if "--texts" in sys.argv:
    meta = subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked"], cwd=root, check=True, capture_output=True, encoding="utf8").stdout
    texts, missing = collections.defaultdict(list), []
    for p in json.loads(meta)["packages"]:
        if (p["name"], p["version"]) not in used:
            continue
        crate = f"{p['name']} {p['version']}"
        folder = pathlib.Path(p["manifest_path"]).parent
        files = [f for f in sorted(folder.iterdir()) if f.is_file() and f.name.upper().startswith(("LICEN", "COPYING", "NOTICE", "UNLICENSE"))]
        for f in files:
            # 同じ文面は 1 つにまとめる
            texts["\n".join(f.read_text(encoding="utf8", errors="replace").split("\n")).strip()].append(crate)
        if not files:
            missing.append(f"{crate}: {p['license']}  {p.get('repository') or ''}")
    line = "=" * 80
    parts = [f"{line}\n{', '.join(dict.fromkeys(v))}\n{line}\n\n{k}\n" for k, v in texts.items()]
    parts.append(f"{line}\n配布物に全文が入っていなかったクレート\n{line}\n\n" + "\n".join(missing) + "\n")
    pathlib.Path(sys.argv[sys.argv.index("--texts") + 1]).write_text("\n".join(parts), encoding="utf8", newline="\n")
    print(f"{len(texts)} 種類の全文、全文のないクレート {len(missing)} 個")
    sys.exit()
rows = [f"| {k} | {', '.join(sorted(v))} |" for k, v in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0]))]
table = "\n".join(["| ライセンス | クレート |", "|---|---|", *rows]) + "\n"
text = path.read_text(encoding="utf8")
new = text.split(MARK)[0] + MARK + table
if "--check" in sys.argv:
    sys.exit(None if new == text else "THIRD_PARTY.md が古くなっています")
path.write_text(new, encoding="utf8", newline="\n")
print(f"{sum(map(len, groups.values()))} 個のクレート、{len(groups)} 種類のライセンス")
