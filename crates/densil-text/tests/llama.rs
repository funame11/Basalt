//! llama.cpp と同じトークン列になることを、実物の語彙で確かめる。
//! 期待値は tools/fixtures/text.py で作る。`DENSIL_DNST` に変換済みのモデルが必要。

use densil_format::dnst::Dnst;
use densil_text::{ChatTemplate, Tokenizer};
use serde_json::Value;

#[test]
#[ignore = "実物のモデルが必要"]
fn matches_llama_cpp() {
    let path = std::env::var("DENSIL_DNST").expect("DENSIL_DNST が必要");
    let spec = Dnst::open(path.as_ref()).unwrap().tokenizer().unwrap();
    let t = Tokenizer::new(&spec).unwrap();
    let chat = ChatTemplate::new(
        spec.chat_template.as_deref().unwrap(),
        t.bos_text(),
        t.eos_text(),
    )
    .unwrap();
    let want: Value = serde_json::from_str(include_str!("fixtures/llama.json")).unwrap();
    let ids = |v: &Value| -> Vec<u32> { serde_json::from_value(v["tokens"].clone()).unwrap() };
    let mut wrong = Vec::new();
    for c in want["texts"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let got = t.encode(text).unwrap();
        if got != ids(c) {
            wrong.push(format!("{text:?}\n  {got:?}\n  {:?}", ids(c)));
        }
        assert_eq!(t.decode(&got).unwrap(), text);
    }
    for (i, c) in want["chats"].as_array().unwrap().iter().enumerate() {
        let tools = Some(&c["tools"]).filter(|v| !v.is_null());
        let got = chat
            .render(&c["messages"], tools, c["kwargs"].as_object().unwrap())
            .unwrap();
        // llama-server は BOS をテンプレートの結果から除いて返す
        let got = got.strip_prefix(&t.bos_text()).unwrap();
        assert_eq!(got, c["prompt"].as_str().unwrap(), "会話 {i}");
        if t.encode(got).unwrap() != ids(c) {
            wrong.push(format!("会話 {i}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
