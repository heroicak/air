"""Preprocessing: aggregate to hourly, create rolling features, label AQI category.

Usage:
    python -m skyshield.preprocess --in data/raw/pm25.csv --out data/processed/hourly.csv
"""
import argparse, os
import pandas as pd
from .utils import pm25_to_aqi_category
from .config import PROCESSED_DIR

def prepare_data(df):
    if 'datetime_utc' not in df.columns:
        raise ValueError('Input CSV must have datetime_utc column')
    df = df.set_index(pd.to_datetime(df['datetime_utc']))
    hourly = df['value'].resample('1H').mean().rename('pm25').to_frame()
    hourly['pm25'] = hourly['pm25'].interpolate(limit=6).fillna(method='bfill').fillna(method='ffill')
    hourly = hourly.reset_index().rename(columns={'index':'datetime_utc'})
    hourly['hour'] = hourly['datetime_utc'].dt.hour
    hourly['dayofweek'] = hourly['datetime_utc'].dt.dayofweek
    hourly['month'] = hourly['datetime_utc'].dt.month
    hourly['pm25_3h_mean'] = hourly['pm25'].rolling(window=3, min_periods=1).mean()
    hourly['pm25_6h_mean'] = hourly['pm25'].rolling(window=6, min_periods=1).mean()
    hourly['pm25_24h_mean'] = hourly['pm25'].rolling(window=24, min_periods=1).mean()
    hourly['aqi_cat'] = hourly['pm25'].apply(pm25_to_aqi_category)
    hourly = hourly.dropna().reset_index(drop=True)
    return hourly

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='infile', required=True)
    parser.add_argument('--out', dest='outfile', default=os.path.join(PROCESSED_DIR, 'hourly.csv'))
    args = parser.parse_args()
    df = pd.read_csv(args.infile, parse_dates=['datetime_utc'])
    hourly = prepare_data(df)
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    hourly.to_csv(args.outfile, index=False)
    print('Saved processed hourly data to', args.outfile)

if __name__ == '__main__':
    main()
