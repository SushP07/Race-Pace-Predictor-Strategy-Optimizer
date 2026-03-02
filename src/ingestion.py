import fastf1
import pandas as pd
import yaml
import os

def ingest_data():
    # Load parameters from params.yaml
    with open("params.yaml", 'r') as fd:
        params = yaml.safe_load(fd)
    
    config = params['ingestion']
    
    # Enable caching to speed up subsequent runs
    if not os.path.exists('cache'):
        os.makedirs('cache')
    fastf1.Cache.enable_cache('cache')

    # Download Session
    session = fastf1.get_session(config['year'], config['track'], config['session'])
    session.load()
    
    # Convert Laps to DataFrame
    laps_df = session.laps
    
    # Save to data/raw/
    raw_path = os.path.join("data", "raw", "telemetry_raw.csv")
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    laps_df.to_csv(raw_path, index=False)
    
    print(f"✅ Successfully ingested {config['track']} {config['year']} data to {raw_path}")

if __name__ == "__main__":
    ingest_data()