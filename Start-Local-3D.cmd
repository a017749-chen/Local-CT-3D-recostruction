@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [!] .venv environment not found.
  echo Please run Install-Local-3D.cmd first to create the Python environment.
  pause
  exit /b 1
)
echo Starting Local TotalSegmentator ^& nnU-Net v2 Liver 3D Reconstruction Server on http://127.0.0.1:5055 ...
start "" http://127.0.0.1:5055
".venv\Scripts\python.exe" app.py
