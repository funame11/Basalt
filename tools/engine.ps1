# engine/ をビルドしてテストする。例: tools\engine.ps1 / tools\engine.ps1 -Source proto\step
# 既定では、この PC の GPU だけを対象にして速くビルドする。配布用は -Gpu all
param([string]$Source = 'engine', [string]$Config = 'Release', [string]$Gpu = 'native', [string]$Test = '', [switch]$NoTest)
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

cmake -S $src -B $build -G Ninja "-DCMAKE_BUILD_TYPE=$Config" "-DCMAKE_CUDA_ARCHITECTURES=$(if ($Gpu -eq 'all') { '75;86;89;120' } else { $Gpu })"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build $build
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if (-not $NoTest) {
    # 空の -R は PowerShell 5.1 で値なしになるため、指定されたときだけ渡す
    $filter = if ($Test) { '-R', $Test } else { @() }
    ctest --test-dir $build --output-on-failure --no-tests=error @filter
    exit $LASTEXITCODE
}
