@echo off
python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete! Next run:
echo   1) python 1_collect_data.py
echo   2) python 2_train_model.py
echo   3) python 3_realtime_predict.py
pause
