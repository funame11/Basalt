//! 文章をトークン列にして表示する。llama.cpp との照合(`tools/quality/tokens.py`)に使う。
//!
//! 使い方: `tokenize <モデル.gguf> <文章.txt>`

use densil_format::gguf::Gguf;
use densil_format::tokenizer::TokenizerSpec;
use densil_text::Tokenizer;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, text] = &args[..] else {
        return Err("使い方: tokenize <モデル.gguf> <文章.txt>".into());
    };
    let spec = TokenizerSpec::from_meta(&Gguf::open(Path::new(model))?.meta)?;
    let t = Tokenizer::new(&spec)?;
    let text = std::fs::read_to_string(text)?;
    let ids = t.encode(&text)?;
    // 正規化する語彙では、文字が合成済みの形に変わる
    if !spec.nfc {
        assert_eq!(t.decode(&ids)?, text, "元の文章に戻りません");
    }
    println!("{ids:?}");
    Ok(())
}
