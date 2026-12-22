//! `basalt` コマンド。

mod model;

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
}

fn main() -> ExitCode {
    let r = match Cli::parse().command {
        Command::Convert(a) => model::convert(a),
        Command::Inspect(a) => model::inspect(a),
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
