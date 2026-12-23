"""P0-10 用のトークン列を、本体モデル自身に生成させる。

  uv run --no-project --python 3.12 tools/drafter/make_sequences.py

6 種類 x 2 件。各種類で 1 件は greedy、もう 1 件は既定の温度 1.0。結果は bench/raw/sequences.{txt,json}。
"""

import json
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench  # noqa: E402

ROOT = bench.ROOT
N_PREDICT = 160


def u(text):
    return {"role": "user", "content": text}


def a(text):
    return {"role": "assistant", "content": text}


def tasks():
    design = (ROOT / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    code = (ROOT / "crates" / "densil-plan" / "src" / "cost.rs").read_text(encoding="utf-8").split("#[cfg(test)]")[0]
    trip = [u("来月、友人と3人で金沢に2泊3日で行きます。どこを回るのがよいですか?"),
            a("1日目は兼六園と金沢城公園、2日目は近江町市場と21世紀美術館、3日目はひがし茶屋街がおすすめです。移動は周遊バスが便利です。"),
            u("1人は足が悪いので、あまり歩けません。"),
            a("それでしたら、坂の多い場所は避け、タクシーを組み合わせましょう。兼六園は桂坂口から入ると比較的平らです。")]
    return [
        ("chat", trip + [u("では、2日目の予定を時間つきで組み直してください。雨の場合の代わりの案もお願いします。")]),
        ("chat", [u("最近、寝つきが悪いです。"), a("就寝前の過ごし方や、カフェインの量はいかがですか?"), u("コーヒーは夕方に1杯です。寝る直前までスマホを見ています。どう直せばよいですか?")]),
        ("code-edit", [u("次のRustコードに、T ごとの帯域を CSV 文字列から読み込む `Profile::from_csv` を追加してください。変更後の `impl Profile` 全体を示してください。\n\n```rust\n" + code + "\n```")]),
        ("code-edit", [u("次のPython関数を、型ヒントと例外処理を付けて書き直してください。\n\n```python\ndef load(path):\n    rows = []\n    f = open(path)\n    for line in f:\n        a, b, c = line.split(',')\n        rows.append({'name': a, 'age': int(b), 'city': c})\n    f.close()\n    return rows\n\ndef by_city(rows):\n    out = {}\n    for r in rows:\n        if r['city'] not in out:\n            out[r['city']] = []\n        out[r['city']].append(r)\n    return out\n```")]),
        ("ja", [u("発酵食品が日本の食文化に与えた影響について、歴史に触れながら800字程度で書いてください。")]),
        ("ja", [u("「夕立のあとの商店街」を題材に、短い物語を書いてください。")]),
        ("json", [u("次の文から予定を抜き出し、JSON配列(title, date, start, end, place, attendees)だけを出力してください。\n\n12月3日10時から11時半まで本社A会議室で山田、佐藤と週次定例。同日14時から15時は田中さんとオンラインで採用面談。12月5日は9時から17時まで幕張メッセで展示会、参加は山田、鈴木、高橋。12月8日13時から14時は経理部で予算確認、佐藤が同席。")]),
        ("json", [u("天気、為替、カレンダー登録の3つのツールを定義するJSON Schemaを、OpenAIのtools形式の配列で出力してください。JSONのみ。")]),
        ("long", [u("次の設計書を読み、要点を箇条書きでまとめてください。\n\n" + design[:7000])]),
        ("long", [u("次の設計書を読み、リスクと、その確かめ方を表にしてください。\n\n" + design[-6000:])]),
        ("en", [u("A train leaves A at 9:00 at 80 km/h. Another leaves B, 300 km away, at 9:45 toward A at 100 km/h. When and where do they meet? Show the steps.")]),
        ("en", [u("Compare optimistic and pessimistic locking for a ticket-booking service, with a recommendation.")]),
    ]


def post(path, body):
    req = urllib.request.Request(bench.URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    bench.RAW.mkdir(parents=True, exist_ok=True)
    cmd = bench.llama_cmd(3, True, 47, 3, 6)
    cmd[cmd.index("-c") + 1] = str(3 * 8192)
    with open(bench.RAW / "sequences.log", "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            bench.wait_ready(proc)

            def go(item):
                i, (kind, messages) = item
                prompt = post("/apply-template", {"messages": messages, "chat_template_kwargs": {"reasoning_effort": "low"}})["prompt"]
                ids = post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
                greedy = i % 2 == 0
                sampling = {"temperature": 0.0} if greedy else {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "min_p": 0.0}
                r = post("/completion", {"prompt": ids, "n_predict": N_PREDICT, "return_tokens": True, "seed": i, "cache_prompt": False, **sampling})
                print(f"{kind:10s} greedy={greedy} prompt {len(ids)} generated {len(r['tokens'])}", flush=True)
                return {"kind": kind, "greedy": greedy, "n_prompt": len(ids), "tokens": ids + r["tokens"], "text": r["content"]}

            with ThreadPoolExecutor(3) as ex:
                seqs = list(ex.map(go, enumerate(tasks())))
        finally:
            proc.terminate()
            proc.wait()
    (bench.RAW / "sequences.json").write_text(json.dumps(seqs, ensure_ascii=False), encoding="utf-8")
    lines = [str(len(seqs))] + [f"{s['n_prompt']} {len(s['tokens'])} " + " ".join(map(str, s["tokens"])) for s in seqs]
    (bench.RAW / "sequences.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
