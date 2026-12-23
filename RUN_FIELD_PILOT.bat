@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python field_pilot.py
echo.
echo Results saved in results\field_pilot\  (summary.csv and per_image.csv)
pause
