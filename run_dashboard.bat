@echo off
echo Starting Super El Nino Agro-Water ML Streamlit Dashboard...
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
    streamlit run app.py
) else (
    streamlit run app.py
)
pause
