# Indian Sign Language (ISL) Motion Sign Recognition — 1-Hour Setup

A complete, runnable Python project for recognizing **dynamic (motion-based) Indian Sign Language signs** in real time using **MediaPipe Holistic** (pose + both hands) and a **PyTorch Bidirectional LSTM + Attention** network.

## 60-Minute Execution Plan

| Time | Step | Command |
| :--- | :--- | :--- |
| **0–10 min** | Create virtual environment & install dependencies | `./setup_and_run.sh` (macOS/Linux) or double-click `setup_and_run.bat` (Windows) |
| **10–25 min** | Record 25 short clips (~1.5s each) for 5 motion signs + `no_sign` | `python 1_collect_data.py` |
| **25–30 min** | Train the Bi-LSTM + Attention model (takes ~30s on CPU) | `python 2_train_model.py` |
| **30–45 min** | Run live webcam recognition & tune threshold if needed | `python 3_realtime_predict.py` |
| **45–60 min** | Test edge cases, add 1–2 extra signs if desired, prep demo | Edit `SIGNS` in `config.py` and re-run steps 1 & 2 |

## Quick Start (Manual Commands)

```bash
# 1. Create and activate a virtual environment (Python 3.9 - 3.11 recommended for MediaPipe)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install packages
pip install -r requirements.txt

# 3. Record your motion signs (default: hello, thank_you, help, please, sorry, no_sign)
python 1_collect_data.py

# 4. Train the model
python 2_train_model.py

# 5. Run live webcam recognition
python 3_realtime_predict.py
```

### Want to test the pipeline in 10 seconds before recording?
```bash
python 1_collect_data.py --demo-synthetic
python 2_train_model.py --epochs 20
```
*(Delete the `data/` folder before recording your real webcam clips.)*

## Recording Tips for High Accuracy
* **Always record `no_sign`:** Sit naturally, move slightly, or rest your hands during `no_sign` clips so the model doesn't trigger false words between signs.
* **Keep upper body + both hands in frame:** Sit about an arm's length from the webcam so both shoulders and hands are visible (keypoint normalization uses your shoulder width).
* **Vary slightly across clips:** Shift your angle or speed slightly across the 25 clips so the model generalizes well.
* **Video file input:** You can also test on a recorded video using `python 3_realtime_predict.py --video path/to/video.mp4`.

## Adding Your Own ISL Signs
Open `config.py` and edit the `SIGNS` list (e.g., add `"water"`, `"good_morning"`, `"namaste"`), then re-run `1_collect_data.py` (it automatically skips signs you already recorded) and `2_train_model.py`.
