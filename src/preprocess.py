import pandas as pd
import sys
import yaml 
import os

## Load parameters from config file
params = yaml.safe_load(open("params.yaml"))['preprocess']

def preprocess_data(input_path, output_path):
    # 1. Load the raw data
    df = pd.read_csv(input_path)
    
    # 2. F1-Specific Cleaning
    # Remove pit laps to avoid skewed timing data
    df = df[df['PitOutTime'].isna() & df['PitInTime'].isna()]

    # 3. Handle Time Conversion
    # Convert 'LapTime' (timedelta string) to total seconds
    df['LapTimeSeconds'] = pd.to_timedelta(df['LapTime']).dt.total_seconds()
    
    # 4. Feature Engineering: Fuel Load Logic
    fuel_start = params.get('fuel_start_kg', 100)
    total_laps = params.get('total_race_laps', 52)
    df['FuelLoad'] = fuel_start * (1 - (df['LapNumber'] / total_laps))

    # 5. NEW: Lag Features for Forecasting
    # This creates 'memory' of previous lap times
    lag_steps = params.get('lag_steps', 3)
    for i in range(1, lag_steps + 1):
        df[f'lap_time_lag_{i}'] = df.groupby('Driver')['LapTimeSeconds'].shift(i)

    # 6. Select Features and Drop NaNs created by lagging
    # We keep Compound (categorical), TyreLife, FuelLoad, and the Lags
    final_features = ['Driver', 'LapNumber', 'Stint', 'Compound', 'TyreLife', 'FuelLoad'] + \
                     [f'lap_time_lag_{i}' for i in range(1, lag_steps + 1)] + \
                     ['LapTimeSeconds']
    
    df = df[final_features].dropna()

    # 7. Save the data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # We keep headers for our multi-model training script
    df.to_csv(output_path, index=False)
    print(f"✅ Preprocessing complete with {lag_steps} lag steps. Saved to {output_path}")

## Run the preprocessing function
if __name__ == "__main__":
    preprocess_data(params['input_path'], params['output_path'])