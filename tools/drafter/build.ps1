# 手元の llama.cpp の DLL に合わせて、-Source のプログラム(既定は probe.cpp)を build/ にビルドする。ヘッダーは同じコミットのものを取得する。
param([string]$Bin = 'C:\MyFolder\AI\llama-cpp\bin', [string]$Commit = 'a902b6a89', [string]$Source = "$PSScriptRoot\probe.cpp")
$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path $Source).Path
$exe = [IO.Path]::GetFileNameWithoutExtension($Source) + '.exe'
$out = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force "$out\inc" | Out-Null
$headers = 'include/llama.h', 'ggml/include/ggml.h', 'ggml/include/ggml-alloc.h', 'ggml/include/ggml-backend.h', 'ggml/include/ggml-cpu.h', 'ggml/include/ggml-opt.h', 'ggml/include/gguf.h'
foreach ($h in $headers) {
    $to = Join-Path "$out\inc" (Split-Path $h -Leaf)
    if (-not (Test-Path $to)) { Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/ggml-org/llama.cpp/$Commit/$h" -OutFile $to }
}
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
Push-Location $out
try {
    foreach ($d in 'llama', 'ggml', 'ggml-base') {
        # 配布物にはインポートライブラリがないため、DLL の公開関数から作る
        $names = & dumpbin /nologo /exports "$Bin\$d.dll" | ForEach-Object { if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)') { $matches[1] } }
        (@('EXPORTS') + $names) | Set-Content -Encoding ascii "$d.def"
        & lib /nologo "/def:$d.def" "/out:$d.lib" /machine:x64 | Out-Null
        if ($LASTEXITCODE) { throw "could not create $d.lib" }
    }
    & cl /nologo /utf-8 /O2 /EHsc /std:c++20 /DLLAMA_SHARED /DGGML_SHARED /DGGML_BACKEND_SHARED /Iinc $Source /link llama.lib ggml.lib ggml-base.lib /out:$exe
    exit $LASTEXITCODE
} finally { Pop-Location }
