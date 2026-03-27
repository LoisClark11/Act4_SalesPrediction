import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
import os
import sys

warnings.filterwarnings('ignore')

# ==========================================
# 1. LOAD AND PREPARE DATA
# ==========================================
def load_and_prepare_data(file_path):
    df = None

    # File existence check
    if not os.path.exists(file_path):
        local_file = os.path.basename(file_path)
        if os.path.exists(local_file):
            print(f"Note: Using local file: {local_file}")
            file_path = local_file
        else:
            raise FileNotFoundError(f"Dataset not found at {file_path} or {local_file}")

    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'])

    # Sort for proper lagging
    df = df.sort_values(by=['Store_ID', 'Date']).reset_index(drop=True)

    # --- Basic Date Features ---
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Year'] = df['Date'].dt.year
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Is_Month_Start'] = df['Date'].dt.is_month_start.astype(int)
    df['Is_Month_End'] = df['Date'].dt.is_month_end.astype(int)

    # --- Feature Engineering (Lags & Rolling) ---
    for i in [1, 2, 3, 7, 14]:
        df[f'Lag_{i}'] = df.groupby('Store_ID')['Sales'].shift(i)

    for window in [7, 14, 30]:
        df[f'Rolling_Mean_{window}'] = df.groupby('Store_ID')['Sales'].transform(
            lambda x: x.rolling(window=window).mean()
        )
        df[f'Rolling_Std_{window}'] = df.groupby('Store_ID')['Sales'].transform(
            lambda x: x.rolling(window=window).std()
        )

    df['EMA_7'] = df.groupby('Store_ID')['Sales'].transform(
        lambda x: x.ewm(span=7).mean()
    )

    # Drop NaNs from feature engineering
    df_clean = df.dropna().copy()
    return df_clean


# ==========================================
# 2. DEFINE MODEL PIPELINE FACTORY
# ==========================================
def get_model_pipeline(model_instance, features):
    numeric_features = [f for f in features if f not in ['Store_ID', 'DayOfWeek', 'Month']]
    categorical_features = ['Store_ID', 'DayOfWeek', 'Month']

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', model_instance)
    ])


# ==========================================
# 3. RUN COMPARISON
# ==========================================
if __name__ == "__main__":

    DATA_PATH = 'sales_data.csv'

    # Load data
    try:
        data = load_and_prepare_data(DATA_PATH)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Feature Set
    features = [
    'Is_Weekend', 'Promotion',
    'Month', 'Day', 'DayOfWeek', 'Store_ID',

    'Lag_1', 'Lag_7', 'Lag_14',

    'Rolling_Mean_7',

    'EMA_7'
    ]

    # Train/Test Split
    X_train_full, X_test_full, y_train, y_test = train_test_split(
        data, data['Sales'], test_size=0.2, random_state=42
    )

    # Models
    models_to_test = {
        "Base MLP (Neural Network)": {
            "model": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=42),
            "features": features
        },
        "Enhanced MLP (Neural Network)": {
            "model": MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                solver='adam',
                alpha=0.001,
                learning_rate_init=0.001,
                max_iter=2000,
                random_state=42
            ),
            "features": features
        },
        "Enhanced Gradient Boosting": {
            "model": GradientBoostingRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                random_state=42
            ),
            "features": features
        }
    }

    # Evaluation Loop
    results = []

    print(f"{'Model Name':<30} | {'MAE':<8} | {'R2 Score':<8}")
    print("-" * 55)

    for name, config in models_to_test.items():
        pipe = get_model_pipeline(config['model'], config['features'])

        X_tr = X_train_full[config['features']]
        X_ts = X_test_full[config['features']]

        pipe.fit(X_tr, y_train)
        preds = pipe.predict(X_ts)

        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        print(f"{name:<30} | {mae:<8.2f} | {r2:<8.2f}")
        results.append({"Model": name, "MAE": mae, "R2": r2})

    print("-" * 55)
    print("Comparison complete. Check console for performance rankings.")