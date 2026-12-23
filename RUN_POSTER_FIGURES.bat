@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
for %%R in (runs runs_finetune) do (
  for %%A in (resnet50 efficientnet_b0 vit_small) do (
    python make_poster_figures.py --runs %%R --arch %%A
  )
)
echo.
echo Figures saved in results\poster_figures\  (one folder per model)
pause
