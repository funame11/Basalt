//! `densil` コマンド。

mod chat;
mod doctor;
mod hub;
mod language;
mod launch;
mod measure;
mod model;
mod open;
mod report;
mod serve;
mod top;

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use densil_core::{Error, Result};
use std::ffi::OsString;
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "densil",
    version,
    about = "Run dense language models bigger than your graphics card"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download, set up and start a model, step by step
    Launch(launch::Launch),
    /// Convert a GGUF or SafeTensors model to .dnst
    Convert(model::Convert),
    /// Show the structure, precision and size of a .dnst file
    Inspect(model::Inspect),
    /// Chat with a model, or answer once with --prompt
    Run(chat::Run),
    /// Start an OpenAI-compatible API server
    Serve(serve::Serve),
    /// Watch a running API server
    Top(top::Top),
    /// Measure speed with 8 fixed prompts (as in docs/BASELINE.md)
    Bench(chat::Bench),
    /// Show this PC's hardware and where the model will be placed
    Doctor(doctor::Doctor),
    /// Show or change the language of messages (en or ja)
    Lang(language::Language),
}

fn main() -> ExitCode {
    language::start();
    let r = run(parse(std::env::args_os()));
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

/// 引数を読む。`--help` の説明も、いまの言語にする。
fn parse(args: impl IntoIterator<Item = OsString>) -> Command {
    let m = language::localized(Cli::command()).get_matches_from(args);
    match Cli::from_arg_matches(&m) {
        Ok(c) => c.command,
        Err(e) => e.exit(),
    }
}

fn run(c: Command) -> Result<()> {
    match c {
        Command::Launch(a) => match launch::launch(a)? {
            Some(args) => run(parse(args)),
            None => Ok(()),
        },
        Command::Convert(a) => model::convert(a),
        Command::Inspect(a) => model::inspect(a),
        Command::Run(a) => chat::run(a),
        Command::Serve(a) => serve::serve(a),
        Command::Top(a) => top::top(a),
        Command::Bench(a) => chat::bench(a),
        Command::Doctor(a) => doctor::doctor(a),
        Command::Lang(a) => language::language(a),
    }
}
