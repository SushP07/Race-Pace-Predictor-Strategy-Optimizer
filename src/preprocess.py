import pandas as pd
import yaml
import os

params = yaml.safe_load(open("params.yaml"))['preprocess']

def preprocess_data(input_path, output_path):
    df = pd.read_csv(input_path)
    print(f"DEBUG: Loaded {len(df)} raw rows.")

    # Convert Time for calculation
    df['LapTimeSeconds'] = pd.to_timedelta(df['LapTime']).dt.total_seconds()
    
    # 1. REMOVE PITS (Be careful here)
    # Let's keep it simple: just remove laps that are clearly pit laps
    df = df[df['PitOutTime'].isna() & df['PitInTime'].isna()]
    print(f"DEBUG: {len(df)} rows remain after removing pit laps.")

    # 2. Add Fuel Load
    df['FuelLoad'] = params['fuel_start_kg'] * (1 - (df['LapNumber'] / params['total_race_laps']))

    # 3. LAGGING LOGIC
    # Crucial: Ensure we group by Driver so we don't lag into another driver's times
    lag_steps = params.get('lag_steps', 3)
    for i in range(1, lag_steps + 1):
        df[f'lap_time_lag_{i}'] = df.groupby('Driver')['LapTimeSeconds'].shift(i)
    
    print(f"DEBUG: Rows before dropping NaNs: {len(df)}")
    
    # 4. FINAL CLEANUP
    df = df.dropna(subset=['LapTimeSeconds'] + [f'lap_time_lag_{i}' for i in range(1, lag_steps + 1)])
    print(f"DEBUG: Final rows for training: {len(df)}")

    if len(df) == 0:
        raise ValueError("CRITICAL: Preprocessing resulted in 0 rows. Check filtering logic.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    preprocess_data(params['input_path'], params['output_path'])