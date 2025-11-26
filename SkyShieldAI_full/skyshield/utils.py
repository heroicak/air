import numpy as np
import joblib
import os
from tensorflow.keras.models import load_model

def pm25_to_aqi_category(pm25):
    """Map PM2.5 (µg/m3) to AQI category integers (US EPA-style simplified).
    0: Good, 1: Moderate, 2: Unhealthy for Sensitive, 3: Unhealthy, 4: Very Unhealthy, 5: Hazardous
    """
    try:
        pm = float(pm25)
    except:
        return 0
    if pm <= 12.0: return 0
    if pm <= 35.4: return 1
    if pm <= 55.4: return 2
    if pm <= 150.4: return 3
    if pm <= 250.4: return 4
    return 5

def save_joblib(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)

def load_joblib(path):
    return joblib.load(path)

def load_keras(path):
    return load_model(path)
