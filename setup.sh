#!/usr/bin/env bash
set -e
echo "==================================================="
echo "Setting up Super El Nino ML Framework Environment"
echo "==================================================="
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "==================================================="
echo "Setup Complete! Run ./run_dashboard.sh to start."
echo "==================================================="
