@echo off
REM Copies the 12 best.pt checkpoints into release_upload\ with the names the app downloads.
REM Upload every file in release_upload\ to a GitHub Release tagged models-v1.
cd /d "%~dp0"
if not exist release_upload mkdir release_upload
for %%M in (resnet50 efficientnet_b0 vit_small) do (
  for %%T in (baseline bgsuppress) do (
    copy /Y "runs\%%M_%%T\best.pt" "release_upload\%%M_%%T.pt" >nul
    copy /Y "runs_finetune\%%M_%%T\best.pt" "release_upload\finetune_%%M_%%T.pt" >nul
  )
)
dir release_upload
echo Done. Now upload these 12 files to the GitHub Release "models-v1".
pause
