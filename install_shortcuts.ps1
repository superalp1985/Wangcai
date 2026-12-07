param(
    [Parameter(Mandatory = $true)][string]$TargetDir,
    [Parameter(Mandatory = $true)][ValidateSet("standard", "lite")][string]$Variant
)

$ErrorActionPreference = "Stop"
$resolvedTarget = [System.IO.Path]::GetFullPath($TargetDir)
$allowedRoot = [System.IO.Path]::GetFullPath($env:PUBLIC)
if (-not $resolvedTarget.StartsWith($allowedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Install target is outside the per-user Programs directory."
}

$baseTitle = -join ([char[]](0x65FA, 0x8D22, 0x7FFB, 0x8BD1))
$title = if ($Variant -eq "lite") { "$baseTitle Lite" } else { $baseTitle }
$appId = if ($Variant -eq "lite") { "WangcaiTranslatorLite" } else { "WangcaiTranslator" }
$launcher = Join-Path $resolvedTarget "start_wangcai.vbs"
$uninstaller = Join-Path $resolvedTarget "uninstall.bat"
$icon = Join-Path $resolvedTarget "assets\wangcai_translate_logo.ico"
$wscript = Join-Path $env:WINDIR "System32\wscript.exe"

$shell = New-Object -ComObject WScript.Shell
$desktop = [Environment]::GetFolderPath("Desktop")
$startMenu = Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs"
$startFolder = Join-Path $startMenu $title
New-Item -ItemType Directory -Force -Path $startFolder | Out-Null

function New-AppShortcut {
    param([string]$Path)
    $shortcut = $shell.CreateShortcut($Path)
    $shortcut.TargetPath = $wscript
    $shortcut.Arguments = "`"$launcher`""
    $shortcut.WorkingDirectory = $resolvedTarget
    if (Test-Path -LiteralPath $icon) {
        $shortcut.IconLocation = "$icon,0"
    }
    $shortcut.Description = "$title - local offline Chinese-English translator"
    $shortcut.Save()
}

New-AppShortcut (Join-Path $desktop "$title.lnk")
New-AppShortcut (Join-Path $startFolder "$title.lnk")

$uninstallShortcut = $shell.CreateShortcut((Join-Path $startFolder "Uninstall $title.lnk"))
$uninstallShortcut.TargetPath = $uninstaller
$uninstallShortcut.WorkingDirectory = $resolvedTarget
$uninstallShortcut.Description = "Uninstall $title"
$uninstallShortcut.Save()

$registryPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$appId"
New-Item -Path $registryPath -Force | Out-Null
Set-ItemProperty -Path $registryPath -Name DisplayName -Value $title
Set-ItemProperty -Path $registryPath -Name DisplayVersion -Value "5.0"
Set-ItemProperty -Path $registryPath -Name Publisher -Value "superalp1985"
Set-ItemProperty -Path $registryPath -Name InstallLocation -Value $resolvedTarget
Set-ItemProperty -Path $registryPath -Name DisplayIcon -Value $icon
Set-ItemProperty -Path $registryPath -Name UninstallString -Value "`"$uninstaller`""
Set-ItemProperty -Path $registryPath -Name NoModify -Value 1 -Type DWord
Set-ItemProperty -Path $registryPath -Name NoRepair -Value 1 -Type DWord
