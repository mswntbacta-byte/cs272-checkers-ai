@echo off
setlocal
title Push Checkers AI to GitHub
cd /d "%~dp0"

where git >nul 2>&1
if errorlevel 1 (
    echo Git is not installed. Get it from https://git-scm.com/download/win and run this again.
    pause
    exit /b 1
)

if not exist .git git init -b main

rem set a name/email for this repo only if none is configured
git config user.name >nul 2>&1 || git config user.name "Muhammad Saad"
git config user.email >nul 2>&1 || git config user.email "mswntbacta-byte@users.noreply.github.com"

git add -A
git commit -m "CS272 P09 Checkers AI: code, tests, experiments, results, report and demo videos"

where gh >nul 2>&1
if not errorlevel 1 (
    echo Creating public repo with GitHub CLI...
    gh repo create cs272-checkers-ai --public --source=. --remote=origin --push
    if not errorlevel 1 goto done
)

echo.
echo If you have not created the repo yet: open https://github.com/new
echo   name: cs272-checkers-ai   visibility: Public   do NOT add a README
echo then press any key to push.
pause >nul
git remote remove origin >nul 2>&1
git remote add origin https://github.com/mswntbacta-byte/cs272-checkers-ai.git
git push -u origin main

:done
echo.
echo Repo: https://github.com/mswntbacta-byte/cs272-checkers-ai
pause
