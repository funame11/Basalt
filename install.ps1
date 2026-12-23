# Densil を、管理者権限なしで導入する。もう一度実行すると、最新の版に更新する。
#   irm https://raw.githubusercontent.com/funame11/Densil/main/install.ps1 | iex
# Windows PowerShell 5.1 の irm で文字が化けないよう、BOM は付けない
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # 進み具合の表示が、取得を大きく遅らせるため
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    # 手元の zip を使うときは DENSIL_ZIP、置き場所を変えるときは DENSIL_HOME を指定する
    $place = if ($env:DENSIL_HOME) { $env:DENSIL_HOME } else { Join-Path $env:LOCALAPPDATA 'Programs\Densil' }
    $base = 'https://github.com/funame11/Densil/releases/latest/download'
    $name = 'densil-windows-x64.zip'

    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { throw 'Densil は 64 ビット(x64)の Windows だけに対応しています。' }
    $gpu = Get-CimInstance Win32_VideoController | Where-Object Name -like '*NVIDIA*' | Select-Object -First 1
    if (-not $gpu) { Write-Warning 'NVIDIA の GPU が見つかりません。導入は続けますが、モデルは動きません。' }

    $temp = Join-Path ([IO.Path]::GetTempPath()) ('densil-' + [guid]::NewGuid())
    New-Item -ItemType Directory $temp | Out-Null
    try {
        $zip = Join-Path $temp $name
        if ($env:DENSIL_ZIP) {
            Copy-Item $env:DENSIL_ZIP $zip
            $sum = Get-Content "$($env:DENSIL_ZIP).sha256" -Raw
        } else {
            Write-Host 'Densil を取得しています...'
            Invoke-WebRequest "$base/$name" -OutFile $zip -UseBasicParsing
            Invoke-WebRequest "$base/$name.sha256" -OutFile "$zip.sha256" -UseBasicParsing
            $sum = Get-Content "$zip.sha256" -Raw
        }
        $want = ($sum -split '\s+')[0]
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $want) { throw '取得したファイルのチェックサムが一致しません。もう一度実行してください。' }
        Expand-Archive $zip (Join-Path $temp 'new')

        $exe = Join-Path $place 'densil.exe'
        if (Get-Process densil -ErrorAction SilentlyContinue | Where-Object Path -eq $exe) { throw 'Densil が動いています。終わらせてから、もう一度実行してください。' }
        New-Item -ItemType Directory $place -Force | Out-Null
        Copy-Item (Join-Path $temp 'new\*') $place -Recurse -Force
    } finally {
        Remove-Item $temp -Recurse -Force
    }

    # 利用者の PATH に加える。%…% の形の項目を壊さないよう、展開せずに読み書きする
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    $path = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    if (($path -split ';') -notcontains $place) {
        $key.SetValue('Path', (@($path.TrimEnd(';'), $place) | Where-Object { $_ }) -join ';', 'ExpandString')
        # 開いているエクスプローラーなどに、変更を知らせる
        [Environment]::SetEnvironmentVariable('DENSIL_INSTALLING', $null, 'User')
    }
    $key.Close()
    if (($env:Path -split ';') -notcontains $place) { $env:Path += ";$place" }

    Write-Host ''
    Write-Host "$(& $exe --version) を $place に入れました。"
    Write-Host '次のコマンドで、モデルを選んで始められます:'
    Write-Host ''
    Write-Host '    densil launch' -ForegroundColor Cyan
    Write-Host ''
}
