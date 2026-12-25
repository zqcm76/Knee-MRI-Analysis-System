@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY="
if defined KNEE_SERVER_PYTHON (
    if exist "%KNEE_SERVER_PYTHON%" set "PY=%KNEE_SERVER_PYTHON%"
)
if not defined PY if exist "D:\Anaconda\envs\myenv\python.exe" set "PY=D:\Anaconda\envs\myenv\python.exe"
if not defined PY if exist "D:\Anaconda\envs\knee_ui\python.exe" set "PY=D:\Anaconda\envs\knee_ui\python.exe"
if not defined PY (
    where python >nul 2>&1
    if not errorlevel 1 set "PY=python"
)

if not defined PY (
    echo [ERROR] No usable Python interpreter was found.
    echo Verify D:\Anaconda\envs\myenv or D:\Anaconda\envs\knee_ui is installed, or set KNEE_SERVER_PYTHON.
    pause
    exit /b 1
)

"%PY%" "%~dp0app\start_studio.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [INFO] Launch failed with exit code %RC%. See log: app\server\temp\launcher_server.log
    pause
)
exit /b %RC%
