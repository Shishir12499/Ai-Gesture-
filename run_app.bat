@echo off
cd /d "%~dp0"

if exist ".venv310\Scripts\streamlit.exe" (
    ".venv310\Scripts\streamlit.exe" run app.py
) else (
    python -m streamlit run app.py
)
