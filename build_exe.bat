@echo off
rem Builds dist\TakedownCounter.exe. Run once on Windows, with Python installed.
cd /d "%~dp0"
if not exist takedown_sound.npy (
    echo takedown_sound.npy is missing. Keep all the files in the same folder.
    pause
    exit /b 1
)
python -m venv build_env || goto :failed
build_env\Scripts\python -m pip install --upgrade pip numpy PyAudioWPatch pyinstaller || goto :failed
build_env\Scripts\python -m PyInstaller --noconfirm --clean --onefile --console --name TakedownCounter --icon icon.ico --collect-all pyaudiowpatch --hidden-import _portaudiowpatch --add-data "takedown_sound.npy;." takedown_counter.py || goto :failed
echo.
echo Done. Share this file: %cd%\dist\TakedownCounter.exe
pause
exit /b 0
:failed
echo.
echo The build failed. Copy the text above to see why.
pause
exit /b 1
