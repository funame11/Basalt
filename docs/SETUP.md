<sub><b>English</b> · <a href="ja/SETUP.md">日本語</a></sub>

# Build from source (Windows)

You don't need this just to use Densil. See the [install guide](INSTALL.md) instead.

## What you need

| Tool | Version tested | How to get it |
|---|---|---|
| NVIDIA driver | 621.47 | Any version from 580 on is fine |
| CUDA Toolkit | 13.5 (nvcc 13.5.79) | The official installer, which also includes Nsight Systems and Nsight Compute |
| Visual Studio 2026 | MSVC 14.51.36231 | The "Desktop development with C++" workload |
| CMake | 4.5.2 | `winget install --id Kitware.CMake -e --scope user` |
| Ninja | 1.13.2 | `winget install --id Ninja-build.Ninja -e --scope user` |
| Rust | 1.99.1 | [rustup](https://rustup.rs) |

Open a new terminal after installing CMake and Ninja.

## Build

Run these in the repository folder:

```powershell
tools\engine.ps1                # compute engine: sets up the environment, builds and tests
cargo build --release --locked  # Densil itself
target\release\densil.exe launch
```

`engine.ps1` builds for the GPU in your PC. Add `-Gpu all` to support other GPU generations too. Use `-NoTest` to skip the tests, or `-Test <regex>` to run only some of them.

## Test

```powershell
cargo test --workspace --locked                               # works without a GPU
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all --check
uv run --no-project --python 3.12 tools\check_docs.py          # links, and that both languages have every page
tools\engine.ps1                                              # needs a GPU
```

[QUALITY.md](QUALITY.md) explains how to test with real models, and [BASELINE.md](BASELINE.md) how to measure speed.

## Make the release zip

```powershell
tools\package.ps1
```

This builds for every supported GPU generation and creates `densil-windows-x64.zip` and its `.sha256` in `dist\`.

To try installing from a local zip, set the environment variable `DENSIL_ZIP` to the zip's path and `DENSIL_HOME` to a test folder, then run `install.ps1` in PowerShell. This changes your user PATH, so restore it afterwards.

If you add or remove a crate, regenerate `THIRD_PARTY.md` with `tools\licenses.py`.

## Documentation

English is the main version (`README.md`, `docs/`). The Japanese version is in `README.ja.md` and `docs/ja/`. When you change one, change the other in the same commit.

## Good to know

A Japanese-language MSVC may print many lines starting with 「メモ: インクルード ファイル」 during the build. They do not affect dependency tracking. `engine.ps1` switches the console to UTF-8 to keep them quiet.
