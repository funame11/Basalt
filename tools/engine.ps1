# engine/ をビルドしてテストする。例: tools\engine.ps1 / tools\engine.ps1 -Source proto\step
param([string]$Source = 'engine', [string]$Config = 'Release', [switch]$NoTest)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$src = Join-Path $root $Source
$build = Join-Path $src 'build'

# 開き直していないターミナルでも、導入済みの CUDA / CMake / Ninja を見つける。
$env:Path = (@('Machine', 'User') | ForEach-Object { [Environment]::GetEnvironmentVariable('Path', $_) }) -join ';'
$env:CUDA_PATH = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -property installationPath
if (-not $vs) { throw 'Visual Studio の C++ ツールが見つかりません。docs/SETUP.md を参照してください。' }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] }
}


# 日本語の MSVC が出すヘッダー一覧を Ninja が処理できるようにする。
cmd /c 'chcp 65001 >nul'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

cmake -S $src -B $build -G Ninja "-DCMAKE_BUILD_TYPE=$Config"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build $build
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if (-not $NoTest) {
    ctest --test-dir $build --output-on-failure --no-tests=error
    exit $LASTEXITCODE
}
