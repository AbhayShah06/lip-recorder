@echo off
cd /d "%~dp0"
start "Recorder server" /min cmd /c node server.mjs
timeout /t 2 /nobreak >nul
set "URL=http://127.0.0.1:5173"
if exist "C:\Program Files\Google\Chrome\Application\chrome.exe" (
  start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" %URL%
) else if exist "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" (
  start "" "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" %URL%
) else if exist "C:\Program Files\Microsoft\Edge\Application\msedge.exe" (
  start "" "C:\Program Files\Microsoft\Edge\Application\msedge.exe" %URL%
) else (
  start "" %URL%
)
