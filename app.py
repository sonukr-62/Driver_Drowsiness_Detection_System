"""
DrowsyGuard - Driver Drowsiness Detection Web Application
Dataset: Aligns with NTHU-DDD (National Tsing Cheng University - Driver Drowsiness Detection)
"""
from flask import Flask, render_template, jsonify, request
import cv2
import numpy as np
import base64
import json
from detector import DrowsinessDetector

app = Flask(__name__)
detector = DrowsinessDetector()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    try:
        data = request.json.get('image', '')
        if not data:
            return jsonify({'error': 'No image provided'}), 400
        header, encoded = data.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'error': 'Could not decode image'}), 400
        result = detector.process_frame(frame)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/reset', methods=['POST'])
def reset():
    detector.reset()
    return jsonify({'status': 'reset'})

@app.route('/status')
def status():
    return jsonify(detector.get_status())

if __name__ == '__main__':
    app.run(debug=True, port=5050, threaded=True)
