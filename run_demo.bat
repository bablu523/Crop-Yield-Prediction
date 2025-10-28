@echo off
REM Run the full demo: train -> predict -> visualize -> serve viewer
REM Run this from project root: Crop-Yield-Prediction

echo === Demo starter: make sure you're in the project root ===
cd /d "%~dp0"

rem -- create venv if missing (fast check)
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtualenv...
    python -m venv .venv
)

rem -- activate venv
call ".venv\Scripts\activate.bat"

rem -- install requirements (optional; skip if already installed)
echo Installing python packages (this may take a while the first time)...
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r model\requirements.txt

rem -- train, predict, visualize
echo Training model...
python model\train_models.py

necho Running quick prediction...
python model\predict.py

necho Generating visualization image...
python model\visualize.py

rem -- start viewer in a new terminal so this window remains free
necho Starting local viewer on http://127.0.0.1:8000/view.html
n
start "Viewer" cmd /k ".venv\Scripts\python.exe -m http.server 8000 --directory saved_model --bind 127.0.0.1"

rem -- open default browser to the viewer page (may open in front of you)
start "" "http://127.0.0.1:8000/view.html"

echo Demo started. When done, close the Viewer terminal to stop the server.
echo Press any key to exit this window...
pause >nul
