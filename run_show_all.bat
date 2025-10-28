@echo off
REM run_show_all.bat - run full pipeline and keep server in foreground so all output shows in one terminal
cd /d "%~dp0"
echo === Activating virtualenv ===
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else (
    echo Virtualenv not found, creating one...
    python -m venv .venv
    call ".venv\Scripts\activate.bat"
)

necho === (Optional) Install requirements (skip if already installed) ===
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r model\requirements.txt

necho.
echo === TRAINING ===
python model\train_models.py
if errorlevel 1 (
    echo Training failed. Press any key to exit.
    pause >nul
    exit /b 1
)

necho.
echo === PREDICTION ===
python model\predict.py

necho.
echo === VISUALIZATION ===
python model\visualize.py

necho.
echo === STARTING SERVER (foreground) ===
echo The HTTP server will run in this terminal and show logs. To stop it press Ctrl+C.
python -m http.server 8000 --directory saved_model --bind 127.0.0.1

necho Server stopped. Demo complete.
pause
