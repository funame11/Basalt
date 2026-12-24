//! 表示する言語の設定と、`--help` の日本語。

use densil_core::lang::{self, Lang};
use densil_core::{Error, Result, say, tr};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Language {
    /// en (English) or ja (Japanese). If left out, show the current one
    #[arg(value_parser = ["en", "ja"])]
    language: Option<String>,
}

const VARIABLE: &str = "DENSIL_LANG";

fn file() -> Option<PathBuf> {
    Some(densil_plan::calibrate::folder()?.join("language"))
}

/// 環境変数、保存した設定、英語の順に決める。
fn chosen(variable: Option<&str>, saved: Option<&str>) -> Lang {
    [variable, saved]
        .into_iter()
        .flatten()
        .find_map(Lang::parse)
        .unwrap_or(Lang::English)
}

pub fn start() {
    let saved = file().and_then(|f| std::fs::read_to_string(f).ok());
    let variable = std::env::var(VARIABLE).ok();
    lang::set(chosen(variable.as_deref(), saved.as_deref()));
}

pub fn language(a: Language) -> Result<()> {
    if let Some(l) = a.language.as_deref().and_then(Lang::parse) {
        let f = file().ok_or_else(|| {
            Error::invalid(tr!(
                "cannot tell where to save the setting. Set {VARIABLE} instead",
                "設定を保存する場所が分かりません。環境変数 {VARIABLE} で指定してください"
            ))
        })?;
        if let Some(d) = f.parent() {
            std::fs::create_dir_all(d).map_err(|e| Error::io(d.display(), e))?;
        }
        std::fs::write(&f, l.code()).map_err(|e| Error::io(f.display(), e))?;
        start();
        if lang::get() != l {
            say!(
                "Saved, but the environment variable {VARIABLE} comes first",
                "保存しましたが、環境変数 {VARIABLE} の指定が優先されます"
            );
        }
    }
    say!(
        "Messages are in English. For Japanese: densil lang ja",
        "表示は日本語です。英語にするには: densil lang en"
    );
    Ok(())
}

/// コマンドの説明を、いまの言語にする。
pub fn localized(c: clap::Command) -> clap::Command {
    match lang::get() {
        Lang::English => c,
        Lang::Japanese => japanese(c),
    }
}

fn translated(s: Option<&clap::builder::StyledStr>) -> Option<&'static str> {
    let s = s?.to_string();
    HELP.iter().find(|(en, _)| *en == s).map(|(_, ja)| *ja)
}

fn japanese(mut c: clap::Command) -> clap::Command {
    if let Some(t) = translated(c.get_about()) {
        c = c.about(t);
    }
    c.mut_args(|a| match translated(a.get_help()) {
        Some(t) => a.help(t),
        None => a,
    })
    .mut_subcommands(japanese)
}

/// 英語の説明と、その日本語。
const HELP: &[(&str, &str)] = &[
    (
        "Download, set up and start a model, step by step",
        "モデルの取得から起動までを、案内に沿って行う",
    ),
    (
        "Convert a GGUF or SafeTensors model to .dnst",
        "GGUF または SafeTensors のモデルを .dnst に変換する",
    ),
    (
        "Show the structure, precision and size of a .dnst file",
        ".dnst の構造、精度、容量を表示する",
    ),
    (
        "Chat with a model, or answer once with --prompt",
        "モデルと対話する。--prompt を付けると 1 回だけ答える",
    ),
    (
        "Start an OpenAI-compatible API server",
        "OpenAI 互換の API サーバーを動かす",
    ),
    (
        "Watch a running API server",
        "動いている API サーバーの状態を表示し続ける",
    ),
    (
        "Measure speed with 8 fixed prompts (as in docs/BASELINE.md)",
        "決まった 8 つの質問で速度を測る(docs/BASELINE.md と同じ条件)",
    ),
    (
        "Show this PC's hardware and where the model will be placed",
        "この PC の環境と、モデルの配置計画を表示する",
    ),
    ("Answer this once, then exit", "1 回だけ答えて終わる"),
    ("System message", "システムメッセージ"),
    (
        "Most tokens to generate per reply",
        "1 回の返答で生成する最大のトークン数",
    ),
    (
        "0 always picks the most likely token. Defaults to the model's recommended value",
        "0 なら常に最も確率の高いトークンを選ぶ。省略するとモデルの推奨値",
    ),
    ("Changes every time if left out", "省略すると毎回変わる"),
    (
        "Reasoning effort, such as low, medium or high (passed to the model's template)",
        "推論の強さ(low、medium、high など。モデルのテンプレートに渡す)",
    ),
    ("Hide the reasoning", "推論の内容を表示しない"),
    ("List of prompts", "質問の一覧"),
    ("Requests to run at once", "同時に進めるリクエストの数"),
    (
        "How many prompts to use. Defaults to all",
        "使う質問の数。省略するとすべて",
    ),
    (
        "Speculation: off, ngram (repeats of earlier text only), or auto (also uses the drafter)",
        "投機の方法。off は使わない、ngram は過去の文の繰り返しだけ、auto はドラフターも使う",
    ),
    (
        "Fix the number of tokens per step when speculating",
        "投機ありのステップのトークン数を固定する",
    ),
    (
        "Reuse computation for prompts that start the same way",
        "同じ書き出しの計算を使い回す",
    ),
    ("0 means greedy", "0 なら greedy"),
    (
        "Instead of prompts, repeat steps of this many tokens and show how their time changes",
        "質問の代わりに、指定したトークン数のステップを繰り返し、時間の変化を見る",
    ),
    (
        "How many seconds to repeat for with --steps",
        "--steps で繰り返す秒数",
    ),
    (
        "JSON file to write the results to",
        "結果を書き出す JSON ファイル",
    ),
    (
        "Load the model, measure its speed on this PC and save the result",
        "モデルを読み込んで時間を測り、そのモデルの係数を保存する",
    ),
    (
        "Measure this PC's speed again and save the result. No model is needed",
        "この PC の速さを測り直して保存する。モデルは要らない",
    ),
    (
        "Write this PC's hardware and measured speeds to a JSON file you can share. It holds no names, paths or serial numbers",
        "この PC の構成と測った速さを、共有できる JSON ファイルに書く。名前、ファイルの場所、固有の番号は含まない",
    ),
    (
        "Don't measure this PC's speed on the first start; use standard values",
        "初回に PC の速さを測らず、標準の値を使う",
    ),
    (
        "Model name (muse or qwen3.8), a .gguf or .dnst file, or hf:owner/name on Hugging Face. If left out, choose from a list",
        "モデルの名前(muse か qwen3.8)、.gguf か .dnst のファイル、または Hugging Face の hf:所有者/名前。省略すると一覧から選ぶ",
    ),
    (
        "Drafter for a .gguf or hf: model: a DFlash-2 drafter, Gemma 4's MTP file, or a small model from the same family. A GGUF file, or hf:owner/name",
        ".gguf か hf: のモデルと使うドラフター。DFlash-2、Gemma 4 の MTP のファイル、同じ系列の小さなモデルのどれか。GGUF ファイルか、hf:所有者/名前",
    ),
    (
        "Folder for models. Defaults to DENSIL_MODELS, or a standard per-user folder",
        "モデルを置くフォルダ。省略すると、環境変数 DENSIL_MODELS か、利用者ごとの決まった場所",
    ),
    (
        "Start without asking anything, including before the download",
        "対話せずに始める。取得の確認も省く",
    ),
    ("Start chatting right away", "選ばずに、すぐ対話を始める"),
    (
        "Start the API server right away",
        "選ばずに、すぐ API サーバーを動かす",
    ),
    ("Port for the API server", "API サーバーのポート"),
    (
        "Only download and convert; don't start",
        "取得と変換だけを行い、起動しない",
    ),
    (
        "Keep the downloaded GGUF after converting it",
        "変換した後も、取得した GGUF を残す",
    ),
    (
        "GGUF file of the main model, or a folder with SafeTensors files and config.json",
        "本体の GGUF ファイル、または SafeTensors と config.json のあるフォルダ",
    ),
    (".dnst file to create", "出力する .dnst ファイル"),
    (
        "GGUF file of a DFlash-2 drafter to include",
        "一緒に入れる DFlash-2 ドラフターの GGUF ファイル",
    ),
    (
        "Precision of SafeTensors matrices (q4_k or q6_k). Quantized GGUF matrices keep theirs",
        "SafeTensors の行列の精度(q4_k か q6_k)。量子化済みの GGUF は元の精度を保つ",
    ),
    (
        "Reduce the output head to this precision (q4_k or q6_k)",
        "出力ヘッドをこの精度に落とす(q4_k か q6_k)",
    ),
    (
        "Reduce the attention matrices to this precision (q4_k or q6_k)",
        "Attention の行列をこの精度に落とす(q4_k か q6_k)",
    ),
    (".dnst file", ".dnst ファイル"),
    (
        "Also check the checksums of all the data",
        "全データのチェックサムも確かめる",
    ),
    (
        "Context length in tokens. Defaults to 8192 or the model's limit",
        "コンテキスト長(トークン)。省略すると 8192 かモデルの上限",
    ),
    (
        "Tokens to keep in the KV cache across all requests. Automatic if left out",
        "すべてのリクエストを合わせて KV に置くトークン数。省略すると自動",
    ),
    (
        "NVIDIA GPU to use: its number in `densil doctor`, or part of its name. Defaults to the one with the most VRAM",
        "使う NVIDIA の GPU。`densil doctor` に出る番号か、名前の一部。省略すると VRAM の最も大きいもの",
    ),
    (
        "Load the .dnst file too, and show where it will be placed",
        "配置計画も見る .dnst ファイル",
    ),
    ("Most VRAM to use, in MiB", "使ってよい VRAM の上限(MiB)"),
    ("Most RAM to use, in MiB", "使ってよい RAM の上限(MiB)"),
    (
        "Layers to send over PCIe every step. Automatic if left out",
        "毎ステップ PCIe で転送する層の数。省略すると自動",
    ),
    ("Don't use the integrated GPU", "内蔵 GPU を使わない"),
    (
        "Don't load the drafter; use the VRAM for FFN layers instead",
        "ドラフターを読み込まない。空いた VRAM には FFN を置く",
    ),
    (
        "Which drafter to use: the separate DFlash-2 one, or MTP (the layer that comes with the model, or Gemma 4's separate file). Automatic if left out",
        "使うドラフター。別に配布される DFlash-2 か、MTP(本体に付属する層か、Gemma 4 の別のファイル)。省略すると自動",
    ),
    (
        "Small .dnst model from the same family that drafts for this one, instead of the drafter that comes with it",
        "候補を作る、同じ系列の小さなモデル(.dnst)。付属のドラフターの代わりに使う",
    ),
    (
        "Don't move layers or change memory use while running",
        "実行中に、層の担当とメモリの使い方を見直さない",
    ),
    (
        "CPU threads. Defaults to the number of physical cores",
        "CPU のスレッド数。省略すると物理コアの数",
    ),
    (
        "Address to listen on. There is no authentication, so don't expose it to a network",
        "待ち受けるアドレス。認証はないので、外に公開しない",
    ),
    (
        "Requests to run at once. Defaults to the most that costs no speed, up to 4",
        "同時に進めるリクエストの数。省略すると、速さを保てる範囲で 4 まで",
    ),
    (
        "Most requests to keep waiting. Beyond this, the server returns 503",
        "待たせておくリクエストの上限。超えると 503 を返す",
    ),
    (
        "Most tokens to generate per reply when a request doesn't say",
        "指定がないときの、1 回の返答で生成する最大のトークン数",
    ),
    (
        "Model name to report in the API. Defaults to the file name",
        "API で名乗るモデルの名前。省略するとファイル名",
    ),
    ("Address of the server", "サーバーのアドレス"),
    ("Seconds between updates", "更新の間隔(秒)"),
    ("Print once, then exit", "1 回だけ表示して終わる"),
    (
        "Show or change the language of messages (en or ja)",
        "表示の言語(en か ja)を表示する、または変える",
    ),
    (
        "en (English) or ja (Japanese). If left out, show the current one",
        "en(英語)か ja(日本語)。省略すると、いまの言語を表示する",
    ),
    (
        "Run dense language models bigger than your graphics card",
        "GPU に収まらない大きな言語モデルを動かす",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use std::collections::HashSet;

    fn helps(c: &clap::Command, all: &mut Vec<String>) {
        all.extend(c.get_about().map(|h| h.to_string()));
        all.extend(
            c.get_arguments()
                .filter_map(|a| Some(a.get_help()?.to_string())),
        );
        c.get_subcommands().for_each(|c| helps(c, all));
    }

    /// 説明を書き加えたときに、日本語を忘れないようにする。
    #[test]
    fn every_help_text_is_translated() {
        let (mut en, mut ja) = (Vec::new(), Vec::new());
        helps(&crate::Cli::command(), &mut en);
        helps(&japanese(crate::Cli::command()), &mut ja);
        assert_eq!(en.len(), ja.len());
        for (en, ja) in en.iter().zip(&ja) {
            assert!(en.is_ascii(), "{en}");
            assert_ne!(en, ja);
        }
        let used: HashSet<_> = en.iter().map(String::as_str).collect();
        for (en, _) in HELP {
            assert!(used.contains(en), "{en}");
        }
    }

    #[test]
    fn the_variable_comes_before_the_saved_setting() {
        assert_eq!(chosen(None, None), Lang::English);
        assert_eq!(chosen(None, Some("ja\n")), Lang::Japanese);
        assert_eq!(chosen(Some("en"), Some("ja")), Lang::English);
        assert_eq!(chosen(Some("?"), Some("ja")), Lang::Japanese);
    }
}
