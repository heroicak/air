"""Training module:
- RandomForest regressor for PM2.5
- RandomForest classifier for AQI category
- LSTM for short-term forecasting

Usage:
    python -m skyshield.train --in data/processed/hourly.csv --models models/
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, classification_report
import joblib
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from .utils import save_joblib
from datetime import datetime

def train_tabular(hourly, models_dir):
    features = ['hour','dayofweek','month','pm25_3h_mean','pm25_6h_mean','pm25_24h_mean']
    X = hourly[features]
    y_reg = hourly['pm25']
    y_clf = hourly['aqi_cat']

    # chronological split
    split_idx = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_reg, y_test_reg = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
    y_train_clf, y_test_clf = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]

    rfr = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rfr.fit(X_train, y_train_reg)
    preds_reg = rfr.predict(X_test)
    mae = mean_absolute_error(y_test_reg, preds_reg)
    rmse = mean_squared_error(y_test_reg, preds_reg, squared=False)
    print(f"RandomForestRegressor MAE={mae:.3f}, RMSE={rmse:.3f}")

    rfcl = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rfcl.fit(X_train, y_train_clf)
    preds_clf = rfcl.predict(X_test)
    acc = accuracy_score(y_test_clf, preds_clf)
    print(f"RandomForestClassifier Accuracy={acc:.3f}")
    print(classification_report(y_test_clf, preds_clf))

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(rfr, os.path.join(models_dir, 'rfr_pm25.joblib'))
    joblib.dump(rfcl, os.path.join(models_dir, 'rfcl_aqi.joblib'))
    print('Saved tabular models to', models_dir)
    return rfr, rfcl

def train_lstm(hourly, models_dir, lookback=24, epochs=20, batch_size=16):
    series = hourly['pm25'].values.reshape(-1,1)
    scaler = MinMaxScaler()
    s = scaler.fit_transform(series)

    X, y = [], []
    for i in range(lookback, len(s)):
        X.append(s[i-lookback:i, 0])
        y.append(s[i,0])
    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    split = int(0.8 * X.shape[0])
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential()
    model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_test,y_test), epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=2)

    preds = model.predict(X_test).flatten()
    preds_inv = scaler.inverse_transform(preds.reshape(-1,1)).flatten()
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()
    mae = mean_absolute_error(y_test_inv, preds_inv)
    print(f"LSTM MAE (test)={mae:.3f}")

    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'lstm_pm25.h5')
    scaler_path = os.path.join(models_dir, 'lstm_scaler.joblib')
    model.save(model_path)
    joblib.dump(scaler, scaler_path)
    print('Saved LSTM and scaler to', models_dir)
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='infile', required=True)
    parser.add_argument('--models', dest='models_dir', default='models')
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    df = pd.read_csv(args.infile, parse_dates=['datetime_utc'])
    rfr, rfcl = train_tabular(df, args.models_dir)
    model = train_lstm(df, args.models_dir, epochs=args.epochs)
    print('Training completed at', datetime.utcnow())

if __name__ == '__main__':
    main()
