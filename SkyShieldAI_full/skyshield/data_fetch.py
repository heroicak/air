"""skyshield.data_fetch
Fetch measurements from OpenAQ and save as CSV.

Usage:
    python -m skyshield.data_fetch --city "Delhi" --parameter "pm25" --days 90 --out data/raw/pm25_delhi.csv
"""
import requests, argparse, os
import pandas as pd
from datetime import datetime, timedelta
from .config import OPENAQ_BASE, RAW_DIR

def fetch_openaq(city='Delhi', parameter='pm25', days=60, limit=10000):
    now = datetime.utcnow()
    date_from = (now - timedelta(days=days)).strftime('%Y-%m-%dT%H:%M:%SZ')
    params = {
        'city': city,
        'parameter': parameter,
        'date_from': date_from,
        'limit': limit,
        'sort': 'desc'
    }
    print(f"Fetching OpenAQ: city={city}, parameter={parameter}, since={date_from}")
    resp = requests.get(OPENAQ_BASE, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    results = data.get('results', [])
    rows = []
    for r in results:
        rows.append({
            'datetime_utc': r['date']['utc'],
            'value': r['value'],
            'parameter': r['parameter'],
            'unit': r.get('unit'),
            'latitude': r.get('coordinates', {}).get('latitude'),
            'longitude': r.get('coordinates', {}).get('longitude'),
            'location': r.get('location')
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df['datetime_utc'] = pd.to_datetime(df['datetime_utc'])
        df = df.sort_values('datetime_utc').reset_index(drop=True)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', default='Delhi')
    parser.add_argument('--parameter', default='pm25')
    parser.add_argument('--days', type=int, default=60)
    parser.add_argument('--out', default=os.path.join(RAW_DIR, 'pm25.csv'))
    args = parser.parse_args()
    df = fetch_openaq(args.city, args.parameter, args.days)
    if df.empty:
        print('No data fetched.')
    else:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        df.to_csv(args.out, index=False)
        print('Saved raw data to', args.out)

if __name__ == '__main__':
    main()
