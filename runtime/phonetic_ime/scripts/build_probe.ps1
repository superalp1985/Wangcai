$Root = "E:\translater_experiments\phonetic_ime"
$Src = Join-Path $Root "scripts\rime_probe.cpp"
$ServerSrc = Join-Path $Root "scripts\rime_server.cpp"
$OutDir = Join-Path $Root "runtime\probe"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Include = Join-Path $Root "runtime\librime\dist\include"
$Lib = Join-Path $Root "runtime\librime\dist\lib"
$Exe = Join-Path $OutDir "rime_probe.exe"
$ServerExe = Join-Path $OutDir "rime_server.exe"

& cl.exe /nologo /EHsc /std:c++17 /I"$Include" "$Src" /link /LIBPATH:"$Lib" rime.lib /OUT:"$Exe"
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
& cl.exe /nologo /EHsc /std:c++17 /I"$Include" "$ServerSrc" /link /LIBPATH:"$Lib" rime.lib /OUT:"$ServerExe"
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}

Copy-Item -LiteralPath (Join-Path $Lib "rime.dll") -Destination $OutDir -Force
Write-Host "Built $Exe"
Write-Host "Built $ServerExe"
