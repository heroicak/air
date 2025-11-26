# Configuration constants for SkyShieldAI
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')

MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')  # top-level models folder
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, '..', 'models'), exist_ok=True)

OPENAQ_BASE = "https://api.openaq.org/v2/measurements"
