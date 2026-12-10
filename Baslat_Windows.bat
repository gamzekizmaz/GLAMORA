@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "CONDA_BAT="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3") do (
  if exist "%%~D\condabin\conda.bat" if not defined CONDA_BAT set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT goto venv
call "%CONDA_BAT%" env list | findstr /b /c:"sanal-taki " >nul
if errorlevel 1 (
  echo sanal-taki ortami kuruluyor. Ilk sefer birkac dakika surer...
  call "%CONDA_BAT%" env create -f environment.yml
  if errorlevel 1 ( echo Kurulum basarisiz. & pause & exit /b 1 )
)
call "%CONDA_BAT%" activate sanal-taki
goto run
:venv
if not exist ".venv\Scripts\activate.bat" (
  echo Anaconda bulunamadi, Python sanal ortami kuruluyor...
  python -m venv .venv || ( echo Python bulunamadi. python.org adresinden Python 3.11 kurun. & pause & exit /b 1 )
  call .venv\Scripts\activate.bat
  pip install -r requirements.txt || ( echo Kurulum basarisiz. & pause & exit /b 1 )
)
call .venv\Scripts\activate.bat
:run
if not exist "assets\jewelry\kolye_inci.png" python -m scripts.make_jewelry
start "" cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8502"
streamlit run app.py --server.port 8502
pause
