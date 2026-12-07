# One-click launcher: Sync -> Start Changsha Mahjong Web Server (WSL2) -> Open Cloudflare Quick Tunnel
# Usage (PowerShell):
#   .\scripts\start_public_table.ps1
#   .\scripts\start_public_table.ps1 -Port 8000 -CpuOnly

param(
    [int]$Port = 8000,
    [switch]$CpuOnly,
    [switch]$SkipSync,
    [string]$Proxy = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Changsha Mahjong - Public Friends Table Launcher" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Sync latest Windows edits to WSL2
if (-not $SkipSync) {
    & "$PSScriptRoot\sync_to_wsl.ps1"
}

# 2. Restart web_server.py in WSL2
Write-Host "`n[1/3] Restarting Changsha Mahjong server in WSL2 (port $Port)..." -ForegroundColor Green
$cpuFlag = if ($CpuOnly) { "--cpu" } else { "" }
wsl -d Ubuntu-22.04 -- bash -lc "pkill -f '[w]eb_server.py' 2>/dev/null || true"
Start-Sleep -Milliseconds 400
$startCmd = "cd ~/changsha-mahjong && setsid -f .venv/bin/python python/web_server.py --host 0.0.0.0 --port $Port $cpuFlag > /tmp/csmj_web.log 2>&1 < /dev/null"
wsl -d Ubuntu-22.04 -- bash -lc $startCmd

# Wait until local server responds
$ready = $false
for ($i = 0; $i -lt 25; $i++) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/state?room=SOLO&seat=0" -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $ready) {
    Write-Host "[ERROR] Web server failed to start. Recent WSL2 log (/tmp/csmj_web.log):" -ForegroundColor Red
    wsl -d Ubuntu-22.04 -- bash -lc "tail -n 30 /tmp/csmj_web.log || true"
    exit 1
}

Write-Host "[OK] Local server is live at http://localhost:$Port/" -ForegroundColor Green

# 3. Locate cloudflared (Windows PATH -> local scripts/bin -> WSL2 -> auto-download)
Write-Host "`n[2/3] Checking cloudflared..." -ForegroundColor Green
$cfExe = $null
$useWslCf = $false

$cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
if ($cmd) {
    $cfExe = $cmd.Source
} else {
    $localBin = Join-Path $PSScriptRoot "bin\cloudflared.exe"
    if (Test-Path $localBin) {
        $cfExe = $localBin
    } else {
        $wslCheck = wsl -d Ubuntu-22.04 -- bash -lc "command -v cloudflared || true"
        if ($wslCheck -and $wslCheck.Trim().Length -gt 0) {
            $useWslCf = $true
        }
    }
}

if (-not $cfExe -and -not $useWslCf) {
    Write-Host "cloudflared not found. Downloading official Cloudflare Quick Tunnel binary..." -ForegroundColor Yellow
    $binDir = Join-Path $PSScriptRoot "bin"
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    $localBin = Join-Path $binDir "cloudflared.exe"
    $dlUrl = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    try {
        Invoke-WebRequest -Uri $dlUrl -OutFile $localBin -UseBasicParsing
        $cfExe = $localBin
        Write-Host "[OK] Downloaded cloudflared to $localBin" -ForegroundColor Green
    } catch {
        Write-Host "[WARN] Auto-download failed. You can install manually with:" -ForegroundColor Yellow
        Write-Host "       winget install --id Cloudflare.cloudflared" -ForegroundColor White
        Write-Host "       Then run: cloudflared tunnel --url http://localhost:$Port" -ForegroundColor White
        exit 1
    }
}

# 4. Launch Cloudflare Quick Tunnel (auto-detect Windows system proxy + HTTP/2)
$effectiveProxy = $Proxy
if (-not $effectiveProxy -and $env:HTTPS_PROXY) {
    $effectiveProxy = $env:HTTPS_PROXY
}
if (-not $effectiveProxy) {
    try {
        $inet = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -ErrorAction SilentlyContinue
        if ($inet -and $inet.ProxyEnable -eq 1 -and $inet.ProxyServer) {
            $ps = [string]$inet.ProxyServer
            if ($ps -notmatch '^https?://') { $ps = "http://$ps" }
            $effectiveProxy = $ps
        }
    } catch {}
}

if ($effectiveProxy) {
    Write-Host "[INFO] Using proxy for Cloudflare API: $effectiveProxy (NO_PROXY=localhost,127.0.0.1)" -ForegroundColor DarkCyan
    $env:HTTP_PROXY = $effectiveProxy
    $env:HTTPS_PROXY = $effectiveProxy
    $env:NO_PROXY = "localhost,127.0.0.1"
}

Write-Host "`n[3/3] Starting Cloudflare Quick Tunnel (HTTP/2) -> http://localhost:$Port" -ForegroundColor Green
Write-Host "      Wait for the 'https://xxxx.trycloudflare.com' URL below." -ForegroundColor Cyan
Write-Host "      Open it -> click '创建好友联机房' -> copy invite link to WeChat!" -ForegroundColor Cyan
Write-Host "      Press Ctrl+C to stop the public tunnel.`n" -ForegroundColor DarkGray

if ($useWslCf) {
    wsl -d Ubuntu-22.04 -- bash -lc "cloudflared tunnel --protocol http2 --url http://localhost:$Port"
} else {
    & $cfExe tunnel --protocol http2 --url "http://localhost:$Port"
}
