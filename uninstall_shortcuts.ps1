param(
    [Parameter(Mandatory = $true)][ValidateSet("standard", "lite")][string]$Variant
)

$ErrorActionPreference = "Stop"
$title = if ($Variant -eq "lite") { "旺财翻译 Lite" } else { "旺财翻译" }
$appId = if ($Variant -eq "lite") { "WangcaiTranslatorLite" } else { "WangcaiTranslator" }
$target = [System.IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA "Programs\$appId"))
$scriptRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
if ($scriptRoot -ne $target) {
    throw "Uninstall must run from the installed application directory."
}

$desktopShortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "$title.lnk"
$startFolder = Join-Path (Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs") $title
Remove-Item -LiteralPath $desktopShortcut -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $startFolder -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$appId" -Recurse -Force -ErrorAction SilentlyContinue

$escapedTarget = $target.Replace("'", "''")
$cleanup = "Start-Sleep -Seconds 2; Remove-Item -LiteralPath '$escapedTarget' -Recurse -Force -ErrorAction SilentlyContinue"
Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $cleanup
