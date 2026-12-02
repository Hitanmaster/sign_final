#!/usr/bin/env bash
set -e
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo ""
echo "Setup complete! Activate the environment anytime with: source venv/bin/activate"
echo "Run the 3 steps:"
echo "  1) python 1_collect_data.py"
echo "  2) python 2_train_model.py"
echo "  3) python 3_realtime_predict.py"
