@echo off
title Awaz Tarjuman
cd /d "%~dp0"
echo Awaz Tarjuman chal raha hai, band mat karo is window ko...
start /min cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8787"
if exist "C:\msys64\ucrt64\bin\python.exe" (
  "C:\msys64\ucrt64\bin\python.exe" run.py
) else (
  python run.py
)
echo.
echo Agar error aaya hai to is window ka screenshot bhejo.
pause
