# DrowsyGuard — Driver Drowsiness Detection Web Application

A real-time driver drowsiness detection system built as a web application, aligned with the **NTHU-DDD Multi-Class Dataset** evaluation protocol.

## Dataset

**NTHU-DDD (National Tsing Hua University — Driver Drowsiness Detection)**
- Multi-class labels: Alert (0), Eye Drowsiness (1), Head Nodding (2), Yawning (3)
- Conditions: glasses, no glasses, sunglasses, night driving
- 5-fold cross-validation protocol
- Download: http://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/

## Project Structure

```
drowsiness_detection/
├── app.py              # Flask web server
├── detector.py         # Core detection engine (PERCLOS + EAR + scoring)
├── dataset.py          # NTHU-DDD dataset loader and preprocessor
├── requirements.txt
├── models/
│   └── model.py        # CNN + LSTM model architecture
├── templates/
│   └── index.html      # Web UI
└── static/
    ├── css/style.css
    └── js/app.js
```

## Installation

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. (Optional) Install TensorFlow for deep learning model
pip install tensorflow

# 3. Run the web app
python app.py
```

Open http://localhost:5050 in your browser.

## Detection Methodology

### Metrics Implemented
| Metric | Description | Threshold |
|--------|-------------|-----------|
| **PERCLOS** | % eye closure in 2-second window | 35% |
| **EAR** | Eye Aspect Ratio | < 0.21 |
| **Score** | Cumulative closure frames | 15 (mild), 25 (severe) |
| **Blink Rate** | Blinks per minute | monitoring |

### Detection Pipeline
1. Face detection (Haar Cascade)
2. Eye ROI extraction
3. Eye state classification (open/closed)
4. PERCLOS computation (rolling 2-second window)
5. Multi-class level assignment (Alert / Mild / Severe)
6. Audio + visual alert generation

### Model Architecture (CNN + LSTM)
```
Input (15 frames × 24×24×1)
  → TimeDistributed CNN (32→32→64 filters)
  → LSTM (128 units)
  → Dense (128 → 64 → 4 classes)
```

## References

1. Weng et al. (2016). Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network. ECCV Workshops.
2. Stancin et al. (2021). A Review of EEG Signal Features and Their Application in Driver Drowsiness Detection Systems. Sensors, 21(11), 3786.
3. Saini & Saini (2014). Driver Drowsiness Detection System and Techniques: A Review. IJCSIT, 5(3), 4245–4249.
4. Boumehed et al. (2016). Driver Drowsiness Detection System. Advances in Systems Science and Application, 16(2).
5. Soukupová & Čech (2016). Real-Time Eye Blink Detection Using Facial Landmarks. CVWW.
