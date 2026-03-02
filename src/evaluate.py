import pandas as pd
import numpy as np
import pickle
import yaml
import os
import mlflow
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Credentials (Updated for current project)
os.environ['MLFLOW_TRACKING_URI'] = 'https://dagshub.com/SushP07/real_time_race_strategy_optimizer.mlflow'
os.environ['MLFLOW_TRACKING_USERNAME'] = 'SushP07'
os.environ['MLFLOW_TRACKING_PASSWORD'] = 'ddca1895a60890680a7fc5233de2cdd830829412'

## Load parameters from config file
params = yaml.safe_load(open("params.yaml"))['train']

def evaluate(data_path, model_paths):
    # Load Data
    data = pd.read_csv(data_path)
    
    # 1. Prepare Features (Mirroring train.py logic)
    df = pd.get_dummies(data, columns=['Compound'])
    numeric_df = df.select_dtypes(include=[np.number]).fillna(0)
    numeric_df = numeric_df.loc[:, (numeric_df != numeric_df.iloc[0]).any()]
    
    X = numeric_df.drop(columns=['LapTimeSeconds'])
    y = numeric_df['LapTimeSeconds']

    # Get the Test Split (using same random state as training)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])

    # Evaluate each model in a loop
    for model_name, path in model_paths.items():
        with mlflow.start_run(run_name=f"Evaluation_{model_name}"):
            print(f"Evaluating {model_name}...")
            
            if model_name == 'lstm':
                # LSTM Logic: Needs Scaling and 3D Reshaping
                scaler = StandardScaler()
                X_test_scaled = scaler.fit_transform(X_test)
                X_test_3d = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))
                
                model = load_model(path)
                predictions = model.predict(X_test_3d).flatten()
            else:
                # Tree-based Logic: Pickle load
                model = pickle.load(open(path, 'rb'))
                predictions = model.predict(X_test)

            # Regression Metrics
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            mae = mean_absolute_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)

            # Log metrics to MLflow
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2_score", r2)

            print(f"{model_name} - RMSE: {rmse:.4f}, R2: {r2:.4f}")

if __name__ == "__main__":
    # Load parameters from config file
    params = yaml.safe_load(open("params.yaml"))
    
    # Pass paths from params.yaml
    model_paths = {
        'rf': params['train']['random_forest']['path'],
        'xgb': params['train']['xgboost']['path'],
        'lstm': params['train']['lstm']['path']
    }
    
    evaluate(params['train']['data'], model_paths)