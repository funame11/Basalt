<sub><a href="../SETUP.md">English</a> · <b>日本語</b></sub>

# ソースからのビルド(Windows)

使うだけなら、この手順は要りません。[導入](INSTALL.md) を見てください。

## 必要なもの

| 用途 | 確かめたバージョン | 導入方法 |
|---|---|---|
| NVIDIA ドライバ | 621.47 | 580 以降ならそのまま使う |
| CUDA Toolkit | 13.5(nvcc 13.5.79) | 公式インストーラー。Nsight Systems と Nsight Compute も入る |
| Visual Studio 2026 | MSVC 14.51.36231 | 「C++ によるデスクトップ開発」 |
| CMake | 4.5.2 | `winget install --id Kitware.CMake -e --scope user` |
| Ninja | 1.13.2 | `winget install --id Ninja-build.Ninja -e --scope user` |
| Rust | 1.99.1 | [rustup](https://rustup.rs) |

CMake と Ninja を入れたあとは、新しいターミナルを開く。

## ビルド

リポジトリのフォルダで実行する。

```powershell
tools\engine.ps1                # 計算エンジン。環境変数の設定、ビルド、テストまで行う
cargo build --release --locked  # 本体
target\release\densil.exe launch
```

`engine.ps1` は、この PC の GPU に合わせてビルドする。ほかの世代の GPU でも動かすなら、`-Gpu all` を付ける。テストを省くには `-NoTest`、一部だけ動かすには `-Test <正規表現>` を付ける。

## テスト

```powershell
cargo test --workspace --locked                               # GPU がなくても動く
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all --check
uv run --no-project --python 3.12 tools\check_docs.py          # 文書のリンクと、日英がそろっているか
tools\engine.ps1                                              # GPU が必要
```

実物のモデルで確かめる方法は [QUALITY.md](QUALITY.md)、速度の測り方は [BASELINE.md](BASELINE.md) にある。

## 配布用の zip を作る

```powershell
tools\package.ps1
```

すべての GPU 世代に向けてビルドし、`dist\` に `densil-windows-x64.zip` と `.sha256` を作る。手元の zip で導入を試すには、環境変数 `DENSIL_ZIP` に zip の場所を、`DENSIL_HOME` に試す置き場所を入れて、`install.ps1` を実行する。利用者の PATH が変わるので、試したあとに戻す。

クレートを増やしたり減らしたりしたら、`tools\licenses.py` で `THIRD_PARTY.md` を作り直す。

## 文書

英語版(`README.md`、`docs/`)を標準とし、日本語版を `README.ja.md` と `docs/ja/` に置く。片方を変えたら、同じコミットでもう片方も変える。

## 注意点

日本語の MSVC では、ビルド中に「メモ: インクルード ファイル」が大量に表示されることがある。依存関係の記録には影響しない。`engine.ps1` はコンソールを UTF-8 にして、この表示を抑える。
