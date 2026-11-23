@echo off
cd /d "%~dp0"
echo Upgrading PyTorch in .venv to CUDA (cu126) build for NVIDIA GPU acceleration...
where uv >nul 2>nul
if %errorlevel%==0 (
  uv pip install --python ".venv\Scripts\python.exe" --no-deps --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
) else (
  ".venv\Scripts\python.exe" -m pip install --no-deps --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
)
".venv\Scripts\python.exe" -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
pause
