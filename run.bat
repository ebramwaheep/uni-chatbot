@echo off
REM Double-click this file to start the UFE Student Assistant chatbot.
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
python -m streamlit run app.py
pause
