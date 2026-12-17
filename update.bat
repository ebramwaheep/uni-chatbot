@echo off
REM Double-click this file anytime (e.g., each new academic year) to pull the latest
REM tuition fees, scholarships, programs, and news from https://ufe.edu.eg/ and rebuild knowledge_base.json.
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
python -u sync_website.py
pause
