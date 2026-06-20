@echo off
setlocal

cd /d E:\translater

echo.
echo [1/5] Current git status
git status --short

echo.
echo [2/5] Stage V4 docs and tracked changes
git add -u
git add README.md
git add RELEASE_V4_NOTES.md
git add GITHUB_UPLOAD_STEPS.md
git add PUSH_TO_GITHUB_V4.bat
git add LICENSE
git add MODEL_LICENSES.md
git add THIRD_PARTY_NOTICES.md
git add OPEN_SOURCE_RELEASE.md
git add runtime/phonetic_ime/runtime/rime_shared/wangcai_master_tone_strict.schema.yaml
git add runtime/phonetic_ime/schemas/wangcai_master_tone_strict.schema.yaml

echo.
echo [3/5] Please check staged files. Do not commit large archives or experiments unless intended.
git status --short

echo.
pause

echo.
echo [4/5] Commit and push
git commit -m "Update Wangcai V4 release docs"
git push origin main

echo.
echo [5/5] Optional release commands
echo If v4.0.0 does not exist yet, run:
echo git tag -a v4.0.0 -m "Wangcai Translator V4"
echo git push origin v4.0.0
echo.
echo Then create the GitHub release:
echo gh release create v4.0.0 --repo superalp1985/Wangcai --title "Wangcai Translator V4" --notes-file E:\translater\RELEASE_V4_NOTES.md --verify-tag

echo.
echo Done.
endlocal
