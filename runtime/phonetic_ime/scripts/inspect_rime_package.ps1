param(
  [string]$Root = "E:\translater_experiments\phonetic_ime"
)

$downloads = Join-Path $Root "downloads"
$runtime = Join-Path $Root "runtime"
New-Item -ItemType Directory -Force -Path $runtime | Out-Null

Write-Host "Downloads:"
Get-ChildItem -LiteralPath $downloads -Force -ErrorAction SilentlyContinue |
  Select-Object Name,Length,LastWriteTime |
  Format-Table -AutoSize

Write-Host "`nKnown runtime files:"
Get-ChildItem -LiteralPath $runtime -Recurse -Force -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -match "rime|weasel|yaml|dll|exe" } |
  Select-Object -First 80 FullName,Length,LastWriteTime |
  Format-Table -AutoSize
