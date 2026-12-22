# 開発環境の準備(Windows)

2026-12-22 に、この手順で動作を確認した。

## 必要なもの

| 用途 | バージョン | 導入方法 |
|---|---|---|
| NVIDIA ドライバ | 621.47 | 既存のものを使う。変更しない |
| CUDA Toolkit | 13.5(nvcc 13.5.79) | 公式インストーラー。ドライバは含まれない |
| Nsight Systems / Compute | 2026.5.2 / 2026.4.1 | CUDA Toolkit に同梱 |
| Visual Studio 2026 | MSVC 14.51.36231 | 「C++ によるデスクトップ開発」 |
| CMake | 4.5.2 | `winget install --id Kitware.CMake -e --scope user` |
| Ninja | 1.13.2 | `winget install --id Ninja-build.Ninja -e --scope user` |
| Rust | 1.99.1 | 導入済み |

CMake と Ninja は管理者権限なしで入る。導入後は、新しいターミナルを開くと使える。

## ビルドの手順

リポジトリの `tools\engine.ps1` を実行すると、環境変数の設定、ビルド、テストまで行う。以下は手動で行う場合の手順である。

CUDA のビルドには MSVC の環境変数が要る。「x64 Native Tools Command Prompt for VS」を開くか、次のファイルを先に実行する。

```
C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat
```

その後、CMake と Ninja でビルドする。

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## 注意点

日本語の Windows では、CUDA のヘッダーで警告 C4819 が大量に出る。`CMakeLists.txt` に次の設定を入れると消える。

```cmake
add_compile_options(
  "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
```

日本語の MSVC では、ビルド中に「メモ: インクルード ファイル」が大量に表示されることがある。依存関係の記録には影響しない。`tools\engine.ps1` はコンソールを UTF-8 にして、この表示を抑える。

## 動作確認の結果

C++20 と CUDA で書いた整数の内積を RTX 4060 で実行し、CPU で求めた値と一致した。導入の前後で、ドライバは 621.47 のまま変わっていない。
