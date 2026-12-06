@echo off
echo ===================================================
echo Setting up Super El Nino ML Framework Environment
echo ===================================================
python -m venv venv
call venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
echo ===================================================
echo Setup Complete! Run run_dashboard.bat to start.
echo ===================================================
pause
