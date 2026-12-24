//! ロジットを比べる入力を、対象のモデルの語彙と会話の書式で作る。
//!
//! 使い方: `inputs [--chat] <モデル.dnst> <出力.txt> <質問.json> <質問の数> <答えのトークン数> [文章.txt=トークン数の上限 ...]`
//! 文章に続けて、質問とモデル自身の答え(greedy)を 1 系列ずつ書く。出力の形式は `tools/quality/llama_logits.cpp` と同じ。
//! `--chat` を付けると、文章を、会話の書式で書いたモデルの答えとして渡す。生の文章の続きを書くようには
//! 作られていないモデルで使う。

use densil_engine::Sampling;
use densil_sched::{Config, Event, Options, Params, Prepared, Request};
use serde_json::{Map, Value, json};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let wrap = args.first().is_some_and(|a| a == "--chat");
    args.drain(..usize::from(wrap));
    let [model, output, prompts, count, n, texts @ ..] = &args[..] else {
        return Err(
            "使い方: inputs <モデル> <出力> <質問> <数> <トークン数> [文章=上限 ...]".into(),
        );
    };
    let o = Options {
        context: 2048,
        ..Options::default()
    };
    let mut r = Prepared::new(Path::new(model), &o)?.start(Config::default(), &mut |_| {})?;
    // 開始のトークンから始める決まりのモデルでは、それがないと答えが大きく乱れ、比べられない
    let bos = r.tokenizer.bos();
    let bos = bos.filter(|_| r.prepared.file.tokenizer().is_ok_and(|t| t.add_bos));
    let mut head: Vec<u32> = bos.into_iter().collect();
    if wrap {
        let m = json!([{"role": "user", "content": "文書を 1 つ書いてください。"}]);
        let mut extra = Map::new();
        extra.insert("reasoning_effort".into(), "none".into());
        let chat = r.chat.as_ref().ok_or("チャットテンプレートがありません")?;
        head = r.tokenizer.encode(&chat.render(&m, None, &extra)?)?;
    }
    // (入力部分の長さ, トークン列)
    let mut all = Vec::new();
    for t in texts {
        let (file, most) = t
            .split_once('=')
            .ok_or("文章は <ファイル>=<上限> の形で渡します")?;
        let mut ids = head.clone();
        ids.extend(r.tokenizer.encode(&std::fs::read_to_string(file)?)?);
        ids.truncate(most.parse()?);
        all.push((ids.len(), ids));
    }
    let list: Value = serde_json::from_str(&std::fs::read_to_string(prompts)?)?;
    let list = list.as_array().ok_or("質問は配列で渡します")?;
    let stops = r.tokenizer.stops().to_vec();
    for p in list.iter().take(count.parse()?) {
        let m = json!([{"role": "user", "content": p["text"]}]);
        let mut extra = Map::new();
        extra.insert("reasoning_effort".into(), "low".into());
        let chat = r.chat.as_ref().ok_or("チャットテンプレートがありません")?;
        let mut ids = r.tokenizer.encode(&chat.render(&m, None, &extra)?)?;
        let start = ids.len();
        r.sched.submit(Request {
            prompt: ids.clone(),
            params: Params {
                max_tokens: n.parse()?,
                sampling: Sampling::GREEDY,
                stops: stops.clone(),
            },
        })?;
        while !r.sched.is_idle() {
            for e in r.step()? {
                if let Event::Token { output, .. } = e {
                    ids.push(output.token);
                }
            }
        }
        all.push((start, ids));
    }
    let mut out = all.len().to_string();
    for (start, ids) in &all {
        println!("{} トークン", ids.len());
        out += &format!("\n{start} {}\n", ids.len());
        out += &ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
    }
    Ok(std::fs::write(output, out + "\n")?)
}
