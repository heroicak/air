# SkyShieldAI: Real-Time ML-Powered Air Purity Tracking & Hazard Forecasting

**Tagline:** Predicting Pollution. Protecting People.

This repository contains a production-ready, modular implementation of the SkyShieldAI system:
- OpenAQ ingestion (live)
- Preprocessing & feature engineering
- Random Forest regression and classification
- LSTM time-series forecasting
- Flask API serving predictions and a simple dashboard
- Fully documented code and a clean folder structure

## Quickstart

1. Create & activate a virtual environment (recommended)
2. Install dependencies:
```
pip install -r requirements.txt
```

3. Fetch data (example for Delhi, PM2.5):
```
python -m skyshield.data_fetch --city "Delhi" --parameter "pm25" --days 90 --out data/raw/pm25_delhi.csv
```

4. Preprocess:
```
python -m skyshield.preprocess --in data/raw/pm25_delhi.csv --out data/processed/hourly_delhi.csv
```

5. Train models:
```
python -m skyshield.train --in data/processed/hourly_delhi.csv --models models/
```

6. Serve API + Dashboard:
```
python app.py
```
Open http://localhost:5000 to view the dashboard.

## Structure
- `skyshield/` - python package (data_fetch, preprocess, train, utils)
- `models/` - saved models (RF, Classifier, LSTM)
- `data/` - raw and processed data (created after running scripts)
- `dashboard/` - static frontend files
- `app.py` - Flask app that serves API and dashboard

## Notes
- This project uses OpenAQ free API for demonstration. If you plan longer ingestion, consider API rate limits.
- For production, containerize (Docker) and schedule ingestion (cron, Airflow).

Author: Madaka V. Kumar
