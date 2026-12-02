@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:5052
python web_dashboard\app.py
pause
