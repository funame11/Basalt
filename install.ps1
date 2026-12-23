# Installs Densil without administrator rights. Run it again to update to the latest version.
#   irm https://raw.githubusercontent.com/funame11/Densil/main/install.ps1 | iex
# Keep this file ASCII-only: Windows PowerShell 5.1 misreads anything else when there is no BOM, and irm | iex fails with one
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # the progress display makes downloads much slower
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    # Set DENSIL_ZIP to use a local zip, and DENSIL_HOME to install somewhere else
    $place = if ($env:DENSIL_HOME) { $env:DENSIL_HOME } else { Join-Path $env:LOCALAPPDATA 'Programs\Densil' }
    $base = 'https://github.com/funame11/Densil/releases/latest/download'
    $name = 'densil-windows-x64.zip'

    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { throw 'Densil only supports 64-bit (x64) Windows.' }
    $gpu = Get-CimInstance Win32_VideoController | Where-Object Name -like '*NVIDIA*' | Select-Object -First 1
    if (-not $gpu) { Write-Warning 'No NVIDIA GPU was found. Installation will continue, but models will not run.' }

    $temp = Join-Path ([IO.Path]::GetTempPath()) ('densil-' + [guid]::NewGuid())
    New-Item -ItemType Directory $temp | Out-Null
    try {
        $zip = Join-Path $temp $name
        if ($env:DENSIL_ZIP) {
            Copy-Item $env:DENSIL_ZIP $zip
            $sum = Get-Content "$($env:DENSIL_ZIP).sha256" -Raw
        } else {
            Write-Host 'Downloading Densil...'
            Invoke-WebRequest "$base/$name" -OutFile $zip -UseBasicParsing
            Invoke-WebRequest "$base/$name.sha256" -OutFile "$zip.sha256" -UseBasicParsing
            $sum = Get-Content "$zip.sha256" -Raw
        }
        $want = ($sum -split '\s+')[0]
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $want) { throw 'The downloaded file does not match its checksum. Please run this again.' }
        Expand-Archive $zip (Join-Path $temp 'new')

        $exe = Join-Path $place 'densil.exe'
        if (Get-Process densil -ErrorAction SilentlyContinue | Where-Object Path -eq $exe) { throw 'Densil is running. Close it, then run this again.' }
        New-Item -ItemType Directory $place -Force | Out-Null
        Copy-Item (Join-Path $temp 'new\*') $place -Recurse -Force
    } finally {
        Remove-Item $temp -Recurse -Force
    }

    # Add to the user PATH. Read and write it unexpanded, so that entries like %...% survive
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    $path = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    if (($path -split ';') -notcontains $place) {
        $key.SetValue('Path', (@($path.TrimEnd(';'), $place) | Where-Object { $_ }) -join ';', 'ExpandString')
        # Tell Explorer and other open programs about the change
        [Environment]::SetEnvironmentVariable('DENSIL_INSTALLING', $null, 'User')
    }
    $key.Close()
    if (($env:Path -split ';') -notcontains $place) { $env:Path += ";$place" }

    Write-Host ''
    Write-Host "Installed $(& $exe --version) in $place"
    Write-Host 'To choose a model and start, run:'
    Write-Host ''
    Write-Host '    densil launch' -ForegroundColor Cyan
    Write-Host ''
    Write-Host 'Messages are in English. For Japanese, run: densil lang ja'
    Write-Host ''
}
