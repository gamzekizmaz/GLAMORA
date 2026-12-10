@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "CONDA_BAT="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%LOCALAPPDATA%\anaconda3") do (
  if exist "%%~D\condabin\conda.bat" if not defined CONDA_BAT set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if defined CONDA_BAT ( call "%CONDA_BAT%" activate sanal-taki ) else ( call .venv\Scripts\activate.bat )
python canli_kamera.py
pause
