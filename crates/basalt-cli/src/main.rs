//! `basalt` コマンド。

mod chat;
mod doctor;
mod model;
mod open;
mod serve;
mod top;

use basalt_core::Error;
use clap::{Parser, Subcommand};
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "basalt", version, about = "Dense LLM 専用の推論エンジン")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// GGUF または SafeTensors のモデルを .dnst に変換する
    Convert(model::Convert),
    /// .dnst の構造、精度、容量を表示する
    Inspect(model::Inspect),
    /// モデルと対話する。--prompt を付けると 1 回だけ答える
    Run(chat::Run),
    /// OpenAI 互換の API サーバーを動かす
    Serve(serve::Serve),
    /// 動いている API サーバーの状態を表示し続ける
    Top(top::Top),
    /// 決まった 8 つの質問で速度を測る(docs/BASELINE.md と同じ条件)
    Bench(chat::Bench),
    /// この PC の環境と、モデルの配置計画を表示する
    Doctor(doctor::Doctor),
}

fn main() -> ExitCode {
    let r = match Cli::parse().command {
        Command::Convert(a) => model::convert(a),
        Command::Inspect(a) => model::inspect(a),
        Command::Run(a) => chat::run(a),
        Command::Serve(a) => serve::serve(a),
        Command::Top(a) => top::top(a),
        Command::Bench(a) => chat::bench(a),
        Command::Doctor(a) => doctor::doctor(a),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            // メモリ不足による拒否は、ほかの失敗と区別できるようにする
            ExitCode::from(if matches!(e, Error::Shortage(_)) {
                3
            } else {
                1
            })
        }
    }
}
