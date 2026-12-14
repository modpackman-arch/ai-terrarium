@echo off
setlocal
cd /d "%~dp0" || exit /b 1
uv run --python 3.12 python -m terrarium.parallel
if errorlevel 1 pause
