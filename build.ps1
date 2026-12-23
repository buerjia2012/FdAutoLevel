param(
    [string]$Gcc = "C:\Users\20124\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin\g++.exe"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$binDir = Join-Path $root "FdAutoLevel.ofx.bundle\Contents\Win64"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null

$dll = Join-Path $binDir "FdAutoLevel.ofx"
& $Gcc -shared -O2 -std=c++17 -static -Wall -Wextra -finput-charset=UTF-8 -fexec-charset=UTF-8 `
    -I (Join-Path $root "include") `
    -o $dll (Join-Path $root "FdAutoLevel.cpp")
if ($LASTEXITCODE -ne 0) { throw "plugin build failed ($LASTEXITCODE)" }
Write-Host "Built $dll ($((Get-Item $dll).Length) bytes)"

$test = Join-Path $root "test_core.exe"
& $Gcc -O2 -std=c++17 -static -Wall -Wextra -o $test (Join-Path $root "test_core.cpp")
if ($LASTEXITCODE -ne 0) { throw "test build failed ($LASTEXITCODE)" }
Write-Host "Built $test"