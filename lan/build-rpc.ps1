# Build llama.cpp's rpc-server and llama-server on Windows at a pinned commit. UNTESTED (written 2026-11-25).
# Needs Git, CMake and Visual Studio Build Tools; for CUDA add -Backend cuda and the CUDA toolkit.
# Usage: powershell -File build-rpc.ps1 [-Dir C:\llama.cpp-rpc] [-Commit cd959bae9] [-Backend cpu|cuda]
param([string]$Dir = "$env:USERPROFILE\llama.cpp-rpc", [string]$Commit = "cd959bae9", [string]$Backend = "cpu")
$ErrorActionPreference = "Stop"
if (-not (Test-Path "$Dir\.git")) { git clone https://github.com/ggml-org/llama.cpp $Dir }
Set-Location $Dir
git fetch --quiet origin
git cat-file -e "$Commit^{commit}"
git checkout --quiet $Commit
$flags = @("-DGGML_RPC=ON")
if ($Backend -eq "cuda") { $flags += "-DGGML_CUDA=ON" }
cmake -B build @flags
# At commit cd959bae9 the RPC worker target is `ggml-rpc-server` (older llama.cpp called it `rpc-server`).
cmake --build build --config Release -j 4 --target ggml-rpc-server llama-server
Write-Host "built $Commit ($Backend) in $Dir\build\bin"
Write-Host "start a worker: $Dir\build\bin\Release\ggml-rpc-server.exe --host <this-machine-LAN-ip> --port 50052"
