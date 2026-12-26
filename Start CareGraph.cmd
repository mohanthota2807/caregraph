@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
 set "PY=.venv\Scripts\python.exe"
) else (
 set "PY=python"
 if exist "..\..\work\lib\fastapi" set "PYTHONPATH=%CD%\..\..\work\lib"
)
"%PY%" launch.py
if errorlevel 1 pause
