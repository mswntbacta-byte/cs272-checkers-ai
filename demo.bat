@echo off
setlocal
title Checkers AI - CS272 Demo
cd /d "%~dp0"

rem ---- find Python -------------------------------------------------------
set "PY=python"
%PY% --version >nul 2>&1
if errorlevel 1 (
    set "PY=py -3"
    py -3 --version >nul 2>&1
    if errorlevel 1 (
        echo Python was not found. Install Python 3.10+ from python.org and tick "Add to PATH".
        pause
        exit /b 1
    )
)

rem ---- install packages only if missing (first run only) -----------------
%PY% -c "import pygame, pandas, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo First run: installing pygame, pandas and matplotlib...
    %PY% -m pip install -q -r requirements.txt
    if errorlevel 1 (
        echo Package install failed. Check the internet connection and try again.
        pause
        exit /b 1
    )
)

rem ---- precompile once so every option starts instantly -------------------
%PY% -m compileall -q checkers tests >nul 2>&1

:menu
cls
echo  ============================================================
echo    CHECKERS AI  -  CS272 Term Project (P09)
echo    Muhammad Saad  ^|  Shariq Ali  ^|  Muhammad Kundi
echo  ============================================================
echo.
echo    1  Watch: Alpha-Beta (depth 4) vs baseline     [best demo, ~40 s]
echo    2  Watch: Alpha-Beta (depth 6) vs baseline     [deeper search]
echo    3  Play against the AI  (you are Black, depth 4)
echo    4  Play against the AI  (you are White, depth 4)
echo    5  Run the unit tests   (rules, perft, Alpha-Beta = Minimax)
echo    6  Quick experiment run (about 1 minute, saved to results_quick)
echo    7  Open the results folder (figures and CSVs)
echo    8  Console: AI vs baseline, step by step
echo    0  Exit
echo.
echo    In the board window:  + / -  change depth,  N  restart,  Q  quit
echo.
set "choice="
set /p choice="  Choose an option: "

if "%choice%"=="1" %PY% play_pygame.py --watch --seed 2034 --depth 4 --delay 350 & goto menu
if "%choice%"=="2" %PY% play_pygame.py --watch --seed 2056 --depth 6 --delay 250 & goto menu
if "%choice%"=="3" %PY% play_pygame.py --depth 4 & goto menu
if "%choice%"=="4" %PY% play_pygame.py --white --depth 4 & goto menu
if "%choice%"=="5" goto tests
if "%choice%"=="6" goto quick
if "%choice%"=="7" start "" "%~dp0results" & goto menu
if "%choice%"=="8" %PY% play_console.py --watch & goto menu
if "%choice%"=="0" exit /b 0
goto menu

:tests
%PY% -m unittest discover tests -v
pause
goto menu

:quick
%PY% run_experiments.py --quick
pause
goto menu
