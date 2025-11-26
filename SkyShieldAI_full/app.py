"""Flask app for SkyShieldAI
Endpoints:
- GET / -> dashboard
- POST /api/predict -> tabular prediction (PM2.5 + AQI category)
- POST /api/forecast -> LSTM multi-step or next-step forecast
"""
import os, json
from flask import Flask, request, jsonify, send_from_directory, render_template_string
import numpy as np
import joblib
from skyshield.utils import pm25_to_aqi_category
from tensorflow.keras.models import load_model

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
app = Flask(__name__, static_folder='dashboard', template_folder='dashboard')

# Simple model loaders (lazy)
_rfr = None
_rfcl = None
_lstm = None
_lstm_scaler = None

def load_models():
    global _rfr, _rfcl, _lstm, _lstm_scaler
    if _rfr is None:
        _rfr = joblib.load(os.path.join(MODELS_DIR, 'rfr_pm25.joblib'))
    if _rfcl is None:
        _rfcl = joblib.load(os.path.join(MODELS_DIR, 'rfcl_aqi.joblib'))
    if _lstm is None:
        try:
            _lstm = load_model(os.path.join(MODELS_DIR, 'lstm_pm25.h5'))
            _lstm_scaler = joblib.load(os.path.join(MODELS_DIR, 'lstm_scaler.joblib'))
        except Exception as e:
            _lstm = None
            _lstm_scaler = None
    return _rfr, _rfcl, _lstm, _lstm_scaler

@app.route('/')
def index():
    return send_from_directory('dashboard', 'index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    # expects JSON with features or minimal features; defaults to zeros
    payload = request.json or {}
    features = ['hour','dayofweek','month','pm25_3h_mean','pm25_6h_mean','pm25_24h_mean']
    X = np.array([[payload.get(f, 0) for f in features]])
    rfr, rfcl, *_ = load_models()
    pm25_pred = float(rfr.predict(X)[0])
    aqi_cat = int(rfcl.predict(X)[0])
    return jsonify({'pred_pm25': pm25_pred, 'pred_aqi_cat': aqi_cat})

@app.route('/api/forecast', methods=['POST'])
def forecast():
    # expects {"series": [list of recent pm25 values], "steps": 6}
    data = request.json or {}
    series = data.get('series', [])
    steps = int(data.get('steps', 1))
    rfr, rfcl, lstm, scaler = load_models()
    if lstm is None or scaler is None:
        return jsonify({'error':'LSTM model or scaler not available. Train models first.'}), 400
    import numpy as np
    s = scaler.transform(np.array(series).reshape(-1,1)).flatten()
    lookback = lstm.input_shape[1]
    # create input using last lookback values
    x = s[-lookback:].reshape(1, lookback, 1)
    preds = []
    cur = x.copy()
    for _ in range(steps):
        p = lstm.predict(cur)[0,0]
        preds.append(p)
        # append p and slide window
        cur = np.concatenate([cur[:,1:,:], p.reshape(1,1,1)], axis=1)
    preds_inv = scaler.inverse_transform(np.array(preds).reshape(-1,1)).flatten().tolist()
    return jsonify({'forecast': preds_inv})

# Serve static assets
@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('dashboard', filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
