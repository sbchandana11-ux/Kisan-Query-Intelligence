@echo off
REM Kisan Query Intelligence - Windows launcher
cd /d "%~dp0"
echo Starting Kisan Query Intelligence...
python -m streamlit run app.py
pause