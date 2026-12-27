@echo off
rem SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
rem SPDX-License-Identifier: GPL-3.0-or-later

setlocal

set "PROJECT_ROOT=%~dp0"
set "VOICE_MUFFIN_PYTHONW=%PROJECT_ROOT%.venv\Scripts\pythonw.exe"
set "CONFIG=%PROJECT_ROOT%config\default.toml"

if not exist "%VOICE_MUFFIN_PYTHONW%" (
    echo Missing Voice Muffin virtual-environment Python:
    echo   %VOICE_MUFFIN_PYTHONW%
    echo.
    echo Recreate the virtual environment and install the project dependencies.
    pause
    exit /b 1
)

if not exist "%CONFIG%" (
    echo Missing Voice Muffin configuration:
    echo   %CONFIG%
    pause
    exit /b 1
)

cd /d "%PROJECT_ROOT%"
rem Detach windowed Python so the batch console does not stay open with the GUI.
rem The Windows entry point retains startup tracebacks and displays error dialogs.
start "" "%VOICE_MUFFIN_PYTHONW%" -m voice_muffin.platform.windows.portable_entry --config "%CONFIG%" %*

exit /b %ERRORLEVEL%
