# 配布する zip を dist\ に作る。計算エンジンは、対応するすべての GPU 向けにビルドする。
#   tools\package.ps1            全体をビルドし、テストしてから作る
#   tools\package.ps1 -NoBuild   ビルド済みのものを使う
param([switch]$NoBuild)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$dist = Join-Path $root 'dist'
$name = 'densil-windows-x64'
if (-not $NoBuild) {
    & (Join-Path $PSScriptRoot 'engine.ps1') -Gpu all
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    # Visual C++ のランタイムがない PC でも動くように組み込み、この PC のフォルダ名(利用者の名前を含む)は残さない
    $cargo = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
    $env:CARGO_ENCODED_RUSTFLAGS = "-Ctarget-feature=+crt-static", "--remap-path-prefix=$cargo=cargo", "--remap-path-prefix=$root=densil" -join [char]0x1f
    $env:DENSIL_PACKAGE = '1'
    try { cargo build --release --locked --manifest-path (Join-Path $root 'Cargo.toml') --target-dir (Join-Path $root 'target\package') }
    finally { Remove-Item env:CARGO_ENCODED_RUSTFLAGS, env:DENSIL_PACKAGE }
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
$stage = Join-Path $dist $name
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory $stage -Force | Out-Null
foreach ($f in 'target\package\release\densil.exe', 'engine\build\densil_engine.dll', 'THIRD_PARTY.md') { Copy-Item (Join-Path $root $f) $stage }
$license = Join-Path $root 'LICENSE'
if (Test-Path $license) { Copy-Item $license $stage } else { Write-Warning 'LICENSE is missing. Do not distribute this package.' }
# CUDA ランタイムと CUB の条件
Copy-Item (Join-Path ([Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')) 'EULA.txt') (Join-Path $stage 'CUDA-EULA.txt')
# 使っているクレートのライセンスの全文
uv run --no-project --python 3.12 (Join-Path $PSScriptRoot 'licenses.py') --texts (Join-Path $stage 'LICENSES.txt')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$zip = Join-Path $dist "$name.zip"
Compress-Archive (Join-Path $stage '*') $zip -Force
"$((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower())  $name.zip" | Set-Content "$zip.sha256" -Encoding ascii
Get-ChildItem $dist -File | Select-Object Name, Length
