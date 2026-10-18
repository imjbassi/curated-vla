# Shrink the cvla WSL disk image (C:\WSL\cvla\ext4.vhdx) back to what it actually holds.
# A WSL disk grows as files are written but never shrinks on its own, so deleting data inside
# the distro does not free space on C until the image is compacted.
#
# Run in an ADMIN PowerShell while nothing is training (the run is paused / watchdog disabled):
#     powershell -ExecutionPolicy Bypass -File scripts\compact_wsl_disk.ps1
# Optional first, inside the distro, so freed blocks are reclaimable:  wsl -d cvla -- sudo fstrim -v /
param([string]$Vhdx = "C:\WSL\cvla\ext4.vhdx")

$before = (Get-Item $Vhdx).Length
wsl.exe --shutdown
Start-Sleep 5
$script = Join-Path $env:TEMP "compact_cvla.txt"
@"
select vdisk file="$Vhdx"
attach vdisk readonly
compact vdisk
detach vdisk
"@ | Set-Content -Encoding ascii $script
diskpart /s $script
Remove-Item $script
$after = (Get-Item $Vhdx).Length
"{0}: {1:N1} GB -> {2:N1} GB (freed {3:N1} GB on C)" -f $Vhdx, ($before / 1GB), ($after / 1GB), (($before - $after) / 1GB)
