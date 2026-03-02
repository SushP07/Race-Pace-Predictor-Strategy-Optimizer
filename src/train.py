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
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from dotenv import load_dotenv

load_dotenv()

# Credential Setup
os.environ['MLFLOW_TRACKING_URI'] = 'https://dagshub.com/SushP07/real_time_race_strategy_optimizer.mlflow'
os.environ['MLFLOW_TRACKING_USERNAME'] = 'SushP07'
os.environ['MLFLOW_TRACKING_PASSWORD'] = 'ddca1895a60890680a7fc5233de2cdd830829412'

def hyperparameter_tuning(X_train, y_train, model_type):
    """Performs grid search for tree-based models."""
    if model_type == 'rf':
        model = RandomForestRegressor(random_state=42)
        grid = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
    else:  # xgb
        model = XGBRegressor(random_state=42)
        grid = {'n_estimators': [100, 200], 'learning_rate': [0.01, 0.1]}
    
    gs = GridSearchCV(model, grid, cv=3, n_jobs=-1)
    gs.fit(X_train, y_train)
    return gs.best_estimator_

def train(data_path, model_paths):
    # 1. Load Data
    df = pd.read_csv(data_path)
    
    # 2. Encode Categorical Data
    if 'Compound' in df.columns:
        df = pd.get_dummies(df, columns=['Compound'])
    
    # 3. Clean Features: Keep only numeric and drop constants
    # This prevents the "Division by Zero" during scaling
    numeric_df = df.select_dtypes(include=[np.number]).fillna(0)
    
    # Drop columns that have the same value in all rows
    numeric_df = numeric_df.loc[:, (numeric_df != numeric_df.iloc[0]).any()]
    
    if 'LapTimeSeconds' not in numeric_df.columns:
        raise ValueError("Target column 'LapTimeSeconds' missing from numeric features.")

    X = numeric_df.drop(columns=['LapTimeSeconds'])
    y = numeric_df['LapTimeSeconds']

    print(f"DEBUG: Training on {X.shape[1]} features: {list(X.columns)}")

    # 4. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # MLflow Setup
    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])

    # --- 5. Random Forest Run ---
    with mlflow.start_run(run_name="RF_Baseline"):
        rf_model = hyperparameter_tuning(X_train, y_train, 'rf')
        rmse = np.sqrt(mean_squared_error(y_test, rf_model.predict(X_test)))
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(rf_model, "rf_model")
        os.makedirs(os.path.dirname(model_paths['rf']), exist_ok=True)
        pickle.dump(rf_model, open(model_paths['rf'], 'wb'))
        print(f"✅ RF Baseline Complete. RMSE: {rmse}")

    # --- 6. XGBoost Run ---
    with mlflow.start_run(run_name="XGB_Booster"):
        xgb_model = hyperparameter_tuning(X_train, y_train, 'xgb')
        rmse = np.sqrt(mean_squared_error(y_test, xgb_model.predict(X_test)))
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(xgb_model, "xgb_model")
        pickle.dump(xgb_model, open(model_paths['xgb'], 'wb'))
        print(f"✅ XGB Booster Complete. RMSE: {rmse}")

    # --- 7. LSTM Run (Deep Learning Forecasting) ---
    with mlflow.start_run(run_name="LSTM_Forecaster"):
        # LSTM requires scaling
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        # Reshape for LSTM: [samples, time_steps, features]
        X_train_3d = X_train_s.reshape((X_train_s.shape[0], 1, X_train_s.shape[1]))
        X_test_3d = X_test_s.reshape((X_test_s.shape[0], 1, X_test_s.shape[1]))

        model = Sequential([
            Dense(64, activation='relu', input_shape=(1, X_train_s.shape[1])), # Input layer
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train_3d, y_train, epochs=20, batch_size=32, verbose=0)
        
        # Predict and handle potential NaNs
        y_pred = model.predict(X_test_3d)
        if np.isnan(y_pred).any():
            y_pred = np.nan_to_num(y_pred, nan=np.nanmean(y_train))
            
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mlflow.log_metric("rmse", rmse)
        
        # Save model (Note: .keras is preferred for Keras 3)
        model.save(model_paths['lstm'])
        mlflow.keras.log_model(model, "lstm_model")
        print(f"✅ LSTM Forecaster Complete. RMSE: {rmse}")

if __name__ == "__main__":
    # Load params
    params_file = yaml.safe_load(open("params.yaml"))
    train_params = params_file['train']
    
    # Execute
    train(train_params['data'], {
        'rf': train_params['random_forest']['path'],
        'xgb': train_params['xgboost']['path'],
        'lstm': train_params['lstm']['path']
    })