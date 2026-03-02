import pandas as pd
import numpy as np
import yaml
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def visualize(data_path, model_paths):
    # 1. Load and Prep Data
    df = pd.read_csv(data_path)
    df_plot = df.copy() # Keep a copy for original labels
    
    df = pd.get_dummies(df, columns=['Compound'])
    numeric_df = df.select_dtypes(include=[np.number]).fillna(0)
    numeric_df = numeric_df.loc[:, (numeric_df != numeric_df.iloc[0]).any()]
    
    X = numeric_df.drop(columns=['LapTimeSeconds'])
    y = numeric_df['LapTimeSeconds']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Generate Predictions for the comparison
    # We'll use XGBoost as our primary example for the plot as it was quite accurate
    xgb_model = pickle.load(open(model_paths['xgb'], 'rb'))
    y_pred_xgb = xgb_model.predict(X_test)

    # 3. Create 'Actual vs Predicted' Scatter Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test, y=y_pred_xgb, alpha=0.5, label='Predicted Laps')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2, label='Perfect Prediction')
    plt.title('XGBoost: Actual vs Predicted Lap Times (Silverstone)')
    plt.xlabel('Actual Time (s)')
    plt.ylabel('Predicted Time (s)')
    plt.legend()
    
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/prediction_accuracy.png')
    plt.close()

    # 4. Create 'Tire Degradation' Visualization
    # Let's look at how Lap Time changes with Tyre Life for a single driver
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_plot, x='TyreLife', y='LapTimeSeconds', hue='Compound', marker='o')
    plt.title('Silverstone 2025: Tire Degradation vs Lap Time')
    plt.ylabel('Lap Time (s)')
    plt.grid(True)
    plt.savefig('plots/tire_degradation.png')
    plt.close()

    print("✅ Visualization complete. Check the /plots folder for the PNG files.")

if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml"))
    m_paths = {
        'rf': params['train']['random_forest']['path'],
        'xgb': params['train']['xgboost']['path'],
        'lstm': params['train']['lstm']['path']
    }
    visualize(params['train']['data'], m_paths)