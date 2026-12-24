@echo off
rem Starts the Meetily desktop app in development mode with CUDA.
setlocal
title Meetily - Tauri CUDA Dev
set "ROOT=%~dp0.."
cd /d "%ROOT%\frontend" || goto :failed

if not defined LIBCLANG_PATH set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"

netstat -ano | findstr /r /c:":3118 .*LISTENING" >nul
if not errorlevel 1 (
    echo Meetily already seems to be running: port 3118 is in use.
    echo Close the open Meetily window and try again.
    goto :failed
)

if not exist "node_modules" (
    echo Dependencies are missing. Run this first, from the frontend folder:
    echo   pnpm install --frozen-lockfile
    goto :failed
)

if not exist "src-tauri\binaries\transcribe-helper-x86_64-pc-windows-msvc.exe" (
    echo NOTE: the Cohere Transcribe engine is not built, so it will be unavailable.
    echo       See "Cohere Transcribe 2 engine" in docs\BUILDING.md.
    echo.
)

rem Only informs. Being offline or having no upstream remote is fine.
set "GIT_TERMINAL_PROMPT=0"
set "NEW=0"
git fetch --quiet upstream main >nul 2>&1
for /f %%N in ('git rev-list --count HEAD..upstream/main 2^>nul') do set "NEW=%%N"
if not "%NEW%"=="0" (
    echo NOTE: the original project has %NEW% new commits.
    echo.
)

echo Starting Meetily with CUDA...
echo.
rem pnpm is a batch file: without "call" this script would end here.
call pnpm run tauri:dev:cuda
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
echo Meetily did not start or closed with an error. Details are above.
pause
exit /b 1
