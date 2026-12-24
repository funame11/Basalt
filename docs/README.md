<sub><b>English</b> · <a href="ja/README.md">日本語</a></sub>

# Densil documentation

## Using Densil

| Page | What it covers |
|---|---|
| [Install guide](INSTALL.md) | Requirements, installing, updating, tuning for your PC, uninstalling |
| [Choose a model](MODELS.md) | Built-in models, other GGUF files, quantizations and drafters |
| [API guide](API.md) | The OpenAI-compatible API, its options and limits |
| [Troubleshooting](TROUBLESHOOTING.md) | Errors, slow speed, cut-off replies |
| [Changelog](CHANGELOG.md) | What changed in each version |

## How well it works

| Page | What it covers |
|---|---|
| [Benchmarks](BASELINE.md) | Speed against llama.cpp, and where Densil loses |
| [Output quality](QUALITY.md) | How far each model's probabilities are from llama.cpp |

## How it works

| Page | What it covers |
|---|---|
| [Build from source](SETUP.md) | Tools, building, testing and packaging |
| [Design](DESIGN.md) | Why the work is split this way, and the measurements behind it |
| [Arithmetic](NUMERICS.md) | Rounding and order of operations that keep the output identical |
| [File format](FORMAT.md) | `.dnst` files |
| [Engine ABI](ABI.md) | The boundary between Rust and C++ / CUDA |

## Project records

These record how decisions were made. You don't need them to use Densil.

| Page | What it covers |
|---|---|
| [Plan](plan/PLAN.md) | Goals, tasks and what is left |
| [Phase 4](plan/PHASE4.md) | Plan for more models, quantizations, drafters and automatic tuning |
| [Log](plan/LOG.md) | Finished tasks, measurements and decisions by date |
| [Gate G1](plan/G1.md), [Gate G2](plan/G2.md) | Reviews at the end of Phases 1 and 2 |
