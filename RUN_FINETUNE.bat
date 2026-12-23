@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python finetune.py --all
echo.
echo Results saved in results\finetune\summary.csv  (new models in runs_finetune\)
pause
