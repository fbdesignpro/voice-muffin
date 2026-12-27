@echo off
rem SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
rem SPDX-License-Identifier: GPL-3.0-or-later

set "PROJECT_ROOT=%~dp0"

if not exist "%PROJECT_ROOT%.venv\Scripts\Activate.ps1" (
    echo Missing virtual environment activation script:
    echo   %PROJECT_ROOT%.venv\Scripts\Activate.ps1
    echo.
    echo Recreate the virtual environment, then run:
    echo   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
    pause
    exit /b 1
)

start "" powershell.exe -NoExit -ExecutionPolicy Bypass -Command "Set-Location -LiteralPath '%PROJECT_ROOT%'; & '%PROJECT_ROOT%.venv\Scripts\Activate.ps1'; $Host.UI.RawUI.WindowTitle = 'Voice Muffin Dev PowerShell'"
