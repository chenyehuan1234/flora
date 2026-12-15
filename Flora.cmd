@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\.flora-ready" goto run
echo First setup downloads Python dependencies into .venv.
echo For NVIDIA or an existing PyTorch install, follow README.md instead.
choice /C YN /N /M "Install Flora with CPU PyTorch now? [Y/N] "
if errorlevel 2 exit /b 0
where py >nul 2>&1
if errorlevel 1 (
  python install_flora.py
) else (
  py -3 install_flora.py
)
if errorlevel 1 goto fail
:run
".venv\Scripts\python.exe" -m backend.launch --open
if errorlevel 1 goto fail
exit /b 0
:fail
echo Flora failed to start. See the error above and README.md.
pause
exit /b 1
