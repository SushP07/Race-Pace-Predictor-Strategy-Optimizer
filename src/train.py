import pandas as pd
import numpy as np
import yaml
import os
import pickle
import mlflow
import mlflow.sklearn
import mlflow.keras
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from urllib.parse import urlparse

# Set Tracking Credentials
os.environ['MLFLOW_TRACKING_URI'] = 'https://dagshub.com/SushP07/real_time_race_strategy_optimizer.mlflow'
os.environ['MLFLOW_TRACKING_USERNAME'] = 'SushP07'
os.environ['MLFLOW_TRACKING_PASSWORD'] = '<>'

def hyperparameter_tuning(X_train, y_train, model_type, param_grid):
    """
    Tuning function adapted from your original structure.
    Works for RF and XGBoost.
    """
    if model_type == 'rf':
        base_model = RandomForestRegressor(random_state=42)
    elif model_type == 'xgb':
        base_model = XGBRegressor(random_state=42)
    else:
        return None

    grid_search = GridSearchCV(estimator=base_model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
    grid_search.fit(X_train, y_train)
    
    print(f"Best Hyperparameters for {model_type}: {grid_search.best_params_}")
    return grid_search

def train_models(data_path, rf_params, xgb_params, lstm_params):
    # Load and Prepare Data
    data = pd.read_csv(data_path)
    data = pd.get_dummies(data, columns=['Compound'])
    X = data.drop(columns=['Driver', 'LapTimeSeconds'])
    y = data['LapTimeSeconds']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])

    # --- 1. RANDOM FOREST STAGE ---
    with mlflow.start_run(run_name="RandomForest_Regressor"):
        param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
        grid_search = hyperparameter_tuning(X_train, y_train, 'rf', param_grid)
        best_rf = grid_search.best_estimator_
        
        preds = best_rf.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        
        mlflow.log_metric("rmse", rmse)
        mlflow.log_params(grid_search.best_params_)
        
        os.makedirs(os.path.dirname(rf_params['path']), exist_ok=True)
        pickle.dump(best_rf, open(rf_params['path'], 'wb'))
        mlflow.sklearn.log_model(best_rf, "rf_model")
        print(f"RF Model Saved. RMSE: {rmse}")

    # --- 2. XGBOOST STAGE ---
    with mlflow.start_run(run_name="XGBoost_Regressor"):
        param_grid = {'n_estimators': [100, 200], 'learning_rate': [0.01, 0.1]}
        grid_search = hyperparameter_tuning(X_train, y_train, 'xgb', param_grid)
        best_xgb = grid_search.best_estimator_
        
        preds = best_xgb.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        
        mlflow.log_metric("rmse", rmse)
        mlflow.log_params(grid_search.best_params_)
        
        pickle.dump(best_xgb, open(xgb_params['path'], 'wb'))
        mlflow.sklearn.log_model(best_xgb, "xgb_model")
        print(f"XGB Model Saved. RMSE: {rmse}")

    # --- 3. LSTM STAGE (Forecasting) ---
    with mlflow.start_run(run_name="LSTM_Forecaster"):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Reshape for LSTM [samples, time_steps, features]
        X_train_3d = np.reshape(X_train_scaled, (X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
        X_test_3d = np.reshape(X_test_scaled, (X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

        model = Sequential([
            LSTM(64, input_shape=(1, X_train_scaled.shape[1]), return_sequences=False),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train_3d, y_train, epochs=lstm_params['epochs'], batch_size=32, verbose=0)
        
        preds = model.predict(X_test_3d)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        
        mlflow.log_metric("rmse", rmse)
        model.save(lstm_params['path'])
        mlflow.keras.log_model(model, "lstm_model")
        print(f"LSTM Model Saved. RMSE: {rmse}")

if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml"))
    train_models(
        params['train']['data'],
        params['train']['random_forest'],
        params['train']['xgboost'],
        params['train']['lstm']
    )