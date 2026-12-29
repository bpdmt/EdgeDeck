@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo venv missing & pause & exit /b 1)
set EDGE_PORT=8099
set EDGE_BACKEND=cpu
start "EdgeDeck Server" /min ".venv\Scripts\python.exe" -m edge_deck.server
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8099/"
endlocal