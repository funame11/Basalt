//! ロジットを比べる入力の番号を、別のモデルの語彙で振り直す。
//!
//! 使い方: `retoken <元のモデル.dnst> <入力.txt> <対象のモデル.dnst> <出力.txt>`
//! 文章から作るとき: `retoken <トークン数の上限> <文章,文章,...> <対象のモデル.dnst> <出力.txt>`
//! 入力の形式は `tools/quality/llama_logits.cpp` と同じ。

use densil_format::dnst::Dnst;
use densil_text::Tokenizer;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [from, input, to, output] = &args[..] else {
        return Err("使い方: retoken <元のモデル> <入力> <対象のモデル> <出力>".into());
    };
    let open = |p: &str| Tokenizer::new(&Dnst::open(Path::new(p))?.tokenizer()?);
    let to = open(to)?;
    if let Ok(most) = from.parse::<usize>() {
        let files: Vec<&str> = input.split(',').collect();
        let mut out = files.len().to_string();
        for f in files {
            let mut ids = to.encode(&std::fs::read_to_string(f)?)?;
            ids.truncate(most);
            println!("{f}: {} トークン", ids.len());
            out += &format!("\n{0} {0}\n", ids.len());
            out += &ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
        }
        return Ok(std::fs::write(output, out + "\n")?);
    }
    let from = open(from)?;
    let text = std::fs::read_to_string(input)?;
    let v = text.split_whitespace().map(str::parse::<u32>);
    let v = v.collect::<Result<Vec<_>, _>>()?;
    let mut out = v[0].to_string();
    let mut at = 1;
    for s in 0..v[0] {
        let (prompt, n) = (v[at] as usize, v[at + 1] as usize);
        let ids = &v[at + 2..at + 2 + n];
        let head = to.encode(&from.decode(&ids[..prompt])?)?.len();
        let ids = to.encode(&from.decode(ids)?)?;
        println!("系列 {s}: {n} → {} トークン", ids.len());
        out += &format!("\n{} {}\n", head.min(ids.len()), ids.len());
        out += &ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
        at += 2 + n;
    }
    std::fs::write(output, out + "\n")?;
    Ok(())
}
