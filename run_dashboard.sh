#!/usr/bin/env bash
echo "Starting Super El Nino Agro-Water ML Streamlit Dashboard..."
if [ -d "venv" ]; then
    source venv/bin/activate
fi
streamlit run app.py
