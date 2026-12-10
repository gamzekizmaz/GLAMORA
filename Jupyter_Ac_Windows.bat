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
python -c "import notebook, matplotlib" 2>nul
if errorlevel 1 (
  echo Jupyter kuruluyor, bir kerelik...
  pip install notebook matplotlib || ( echo Kurulum basarisiz. & pause & exit /b 1 )
)
echo Jupyter aciliyor... Bu pencereyi KAPATMAYIN, kapatirsaniz Jupyter de kapanir.
jupyter notebook Taki_Deneme.ipynb
pause
