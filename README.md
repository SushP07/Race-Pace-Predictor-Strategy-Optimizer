# 🏎️ Real-Time Race Strategy Optimizer: Silverstone 2025

This project implements a professional MLOps pipeline to predict Formula 1 lap times using high-fidelity telemetry. By leveraging **DVC** for data versioning and **MLflow** for experiment tracking, we compare traditional Machine Learning (Random Forest, XGBoost) with Deep Learning (LSTM) to find the most accurate "Pit Wall" assistant.

## 🏗️ Project Architecture
![Pipeline Preview](f1_pipeline_preview.gif)

## 1. Setup and Installation
```bash
# Clone the repository
git clone https://github.com/your-username/Real_Time_Race_Strategy_Optimizer.git
cd Real_Time_Race_Strategy_Optimizer
# Create a new environment
python -m venv venv

# Activate the environment
# On Windows:
.\venv\Scripts\activate
# On Unix or MacOS:
source venv/bin/activate

# Install required libraries
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

## 2. Pipeline Execution Steps

The project follows a modular structure. Execute the scripts in the following order:

### Step 1: Data Ingestion
Run the ingestion script to load raw racing data (lap times, tire compounds, weather conditions).
```bash
python src/ingestion.py
```

### Step 2: Preprocessing
Clean the data, handle missing values, and perform feature engineering (e.g., calculating tire age and track evolution).
```bash
python src/preprocess.py
```

### Step 3: Model Training
Train multiple regression models (Linear Regression, Random Forest, and XGBoost) to predict lap time degradation.
```bash
python src/train.py
```

### Step 4: Evaluation
Evaluate the models using metrics like Mean Absolute Error (MAE) and R-squared.
```bash
python src/evaluate.py
```

### Step 5: Visualization
Generate insights and performance charts.
```bash
python src/visualize.py



##  Visualized Inspython src/visualize.py
```

## . Visualized Insights
*   **Model Performance:** The XGBoost model shows high alignment with actual race pace, specifically identifying pace variations during the mid-stint. ![Prediction Accuracy](plots/prediction_accuracy.png) This graph illustrates the model's ability to track the "delta" between predicted and actual lap times, confirming that the XGBoost model effectively filters out noise from traffic while maintaining sensitivity to track evolution.

*   **Tire Degradation:** The tire degradation plot successfully captures the "pace cliff" as `TyreLife` increases, a critical insight for pit-stop planning. ![Tire Degradation](plots/tire_degradation.png)
    This visualization highlights the exponential increase in lap times as the rubber compound wears down. By identifying the exact lap where the "cliff" occurs, the strategy team can optimize the pit window to avoid significant time loss.


*   **Tire Degradation:** The tire degradation plot successfully captures the "pace cliff" as `TyreLife` increases, a critical insight for pit-stop planning.


### Step 6 . Final Conclusion
While the LSTM provided unique insights into sequential lap behavior, **XGBoost** emerged as the winner for the Silverstone 2025 dataset with an **RMSE of 1.20s**. Its ability to handle non-linear features like fuel load and tire compounds makes it the most reliable tool for real-time race strategy optimization.
