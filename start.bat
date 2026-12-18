@echo off
REM One-command launcher for MMVII Studio (Windows).
REM Bootstraps a local .venv on first run so photogrammetry users don't have to manage Python.
setlocal
set "ROOT=%~dp0"
set "VENV=%ROOT%.venv"
set "PY=%VENV%\Scripts\python.exe"

if not exist "%PY%" (
    echo MMVII Studio: first-time setup ^(creating local Python environment^)...
    where uv >nul 2>&1
    if %ERRORLEVEL%==0 (
        uv venv "%VENV%" || exit /b 1
        uv pip install --python "%PY%" -e "%ROOT%" || exit /b 1
    ) else (
        where py >nul 2>&1
        if %ERRORLEVEL%==0 (
            py -3 -m venv "%VENV%" || exit /b 1
        ) else (
            python -m venv "%VENV%" || exit /b 1
        )
        "%PY%" -m pip install --upgrade pip || exit /b 1
        "%PY%" -m pip install -e "%ROOT%" || exit /b 1
    )
)

"%PY%" -m mmvii_studio %*
