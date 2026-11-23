@echo off
cd /d "%~dp0"
echo ============================================================================
echo  Local CT Liver, Tumor, Gallbladder ^& Vessel 3D Reconstruction Setup
echo ============================================================================
echo.
set /p DL_WEIGHTS="Pre-download TotalSegmentator CT weights (~1.2 GB) now? [Y/N, default N]: "
if /i "%DL_WEIGHTS%"=="Y" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_local_env.ps1" -DownloadWeights
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_local_env.ps1"
)
echo.
pause
