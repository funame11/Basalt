"""文書のリンク(ファイルと見出し)が切れていないか、英語版と日本語版がそろっているかを確かめる。

  uv run --no-project --python 3.12 tools/check_docs.py
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def anchors(path):
    """GitHub が見出しから作る id。"""
    seen, out, code = {}, set(), False
    for line in path.read_text(encoding="utf-8").split("\n"):
        code ^= line.startswith("```")
        m = None if code else re.match(r"#{1,6} (.+)", line)
        if m:
            text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", m[1]).strip().lower()
            slug = re.sub(r"[^\w\- ]", "", text).replace(" ", "-")
            n = seen.get(slug, 0)
            seen[slug] = n + 1
            out.add(f"{slug}-{n}" if n else slug)
    return out


def main():
    listed = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "*.md"], cwd=ROOT, text=True)
    files = [p for p in (ROOT / f for f in listed.split()) if p.exists()]
    bad = []
    for f in files:
        text = re.sub(r"```.*?```|`[^`\n]*`", "", f.read_text(encoding="utf-8"), flags=re.S)
        for url in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:href|src|srcset)="([^"]+)"', text):
            if re.match(r"[a-z]+:", url):
                continue
            to, _, at = url.partition("#")
            target = (f.parent / to).resolve() if to else f
            if not target.exists() or (at and target.suffix == ".md" and at not in anchors(target)):
                bad.append(f"{f.relative_to(ROOT)}: {url}")
    docs = ROOT / "docs"
    pages = {p.relative_to(docs).as_posix() for p in files if docs in p.parents}
    en, ja = {p for p in pages if not p.startswith("ja/")}, {p[3:] for p in pages if p.startswith("ja/")}
    bad += [f"片方の言語にしかない: {p}" for p in sorted(en ^ ja)]
    print("\n".join(bad) or f"{len(files)} 個の文書に問題はない")
    return bool(bad)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
