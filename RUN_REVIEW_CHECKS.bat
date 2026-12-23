@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python review_checks.py
echo.
echo Results saved in results\review_checks\  (report.txt has everything)
pause
