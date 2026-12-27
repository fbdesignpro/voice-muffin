@echo off
rem SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
rem SPDX-License-Identifier: GPL-3.0-or-later

setlocal

set "PROJECT_ROOT=%~dp0"
set "VOICE_MUFFIN_PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"
set "VOICE_MUFFIN_PYTHONW=%PROJECT_ROOT%.venv\Scripts\pythonw.exe"
set "POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"

if not exist "%VOICE_MUFFIN_PYTHON%" (
    echo Missing Voice Muffin virtual-environment Python:
    echo   %VOICE_MUFFIN_PYTHON%
    echo.
    echo Create the repository .venv first, then run this file again.
    pause
    exit /b 1
)

cd /d "%PROJECT_ROOT%"

rem Only an explicit dependency install requires closing the source GUI.
if /I not "%~1"=="--install-dependencies" goto build_release

:wait_for_voice_muffin
rem Editable installation replaces the native hook DLL, which Windows locks while the app runs.
"%POWERSHELL%" -NoProfile -Command "$targets = @($env:VOICE_MUFFIN_PYTHON, $env:VOICE_MUFFIN_PYTHONW); $running = @(Get-Process python, pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -in $targets }); if ($running.Count -eq 0) { exit 0 }; Write-Host 'Repository Python processes still running:'; $running | ForEach-Object { Write-Host ('  {0} (PID {1})' -f $_.ProcessName, $_.Id) }; exit 1"
if errorlevel 1 (
    echo.
    echo Close Voice Muffin and the repository Python processes shown above.
    echo Press any key after they have closed, or press Ctrl+C to cancel.
    pause >nul
    echo.
    goto wait_for_voice_muffin
)

echo Installing release-build dependencies...
"%VOICE_MUFFIN_PYTHON%" -m pip install -e ".[dev,whisper,release]"
if errorlevel 1 (
    echo.
    echo Dependency installation failed.
    echo If an Access is denied error names _hooks_native, close Voice Muffin and retry.
    pause
    exit /b 1
)

:build_release
echo.
echo Building the release distribution...
"%POWERSHELL%" -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_ROOT%build-release.ps1"
set "BUILD_EXIT=%ERRORLEVEL%"

if not "%BUILD_EXIT%"=="0" (
    echo.
    echo Release build failed with exit code %BUILD_EXIT%.
    pause
)

exit /b %BUILD_EXIT%
