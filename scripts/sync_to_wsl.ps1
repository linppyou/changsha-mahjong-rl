# Sync project files from Windows workspace to WSL2 native Linux filesystem (~/)
# Avoids slow NTFS /mnt/e I/O during Cargo compilation & PyTorch training.

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DriveLetter = $RepoRoot.Substring(0, 1).ToLower()
$RelPath = $RepoRoot.Substring(2).Replace("\", "/")
$WinDir = "/mnt/$DriveLetter$RelPath"
$WslDir = '$HOME/changsha-mahjong'

Write-Host "Syncing project from $WinDir -> WSL2 $WslDir ..."
wsl -d Ubuntu-22.04 -- bash -lc "mkdir -p $WslDir && rsync -av --delete --exclude 'target/' --exclude '.venv/' --exclude 'runs/' --exclude '__pycache__/' --exclude 'scripts/bin/' --exclude '*.pt' '$WinDir/' '$WslDir/'"
if ($LASTEXITCODE -ne 0) {
    # Fallback to cp if rsync is not installed
    Write-Host "rsync unavailable, falling back to tar copy..."
    wsl -d Ubuntu-22.04 -- bash -lc "mkdir -p $WslDir && tar -C '$WinDir' --exclude='target' --exclude='.venv' --exclude='runs' --exclude='__pycache__' -cf - . | tar -C '$WslDir' -xf -"
}
Write-Host "Sync complete!"
