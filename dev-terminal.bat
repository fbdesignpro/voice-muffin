@echo off
rem SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
rem SPDX-License-Identifier: GPL-3.0-or-later

set "PROJECT_ROOT=%~dp0"

if not exist "%PROJECT_ROOT%.venv\Scripts\activate.bat" (
    echo Missing virtual environment activation script:
    echo   %PROJECT_ROOT%.venv\Scripts\activate.bat
    echo.
    echo Recreate the virtual environment, then run:
    echo   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
    pause
    exit /b 1
)

cd /d "%PROJECT_ROOT%"
title Voice Muffin Dev Shell
call "%PROJECT_ROOT%.venv\Scripts\activate.bat"
cmd /k
