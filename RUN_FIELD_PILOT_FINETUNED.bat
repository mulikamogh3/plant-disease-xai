@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python field_pilot.py --runs runs_finetune --out results/field_pilot_finetuned
echo.
echo Results saved in results\field_pilot_finetuned\  (compare with results\field_pilot\)
pause
