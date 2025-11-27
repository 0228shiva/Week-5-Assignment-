"""
Neural network model module for sales forecasting
Uses MLPRegressor with proper preprocessing pipeline
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import Ridge
import joblib


def split_time_series(df, target_col='total_sales', train_size=0.7, val_size=0.15):
    df = df.sort_values('date')

    # Exclude target + date column
    feature_cols = [c for c in df.columns if c not in [target_col, 'date']]

    X = df[feature_cols].values
    y = df[target_col].values

    # Use the correct date column
    dates = df['date'].values

    n = len(df)
    train_end = int(n * train_size)
    val_end = int(n * (train_size + val_size))

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test, dates


def create_baseline_models():
    """
    Create baseline models for comparison
    
    Returns:
        dict: Dictionary of baseline models
    """
    baselines = {
        'ridge': Ridge(alpha=1.0, random_state=42)
    }
    
    return baselines


    

def evaluate_baseline(X_train, X_val, y_train, y_val):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer

    results = {}

    # Detect categorical columns (dtype=object/string)
    def is_string_array(arr):
        return arr.dtype.kind in {"U", "S", "O"}

    categorical_idx = [i for i in range(X_train.shape[1]) if is_string_array(X_train[:, i])]
    numeric_idx = [i for i in range(X_train.shape[1]) if i not in categorical_idx]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_idx),
            ("num", "passthrough", numeric_idx)
        ]
    )

    # Fit on training
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train_processed)
    X_val_scaled = scaler.transform(X_val_processed)

    # Naive baseline (uses lag_1)
    naive_pred = X_val[:, 0].astype(float)
    results["naive"] = {
        "MAE": mean_absolute_error(y_val, naive_pred),
        "RMSE": np.sqrt(mean_squared_error(y_val, naive_pred)),
        "R2": r2_score(y_val, naive_pred),
    }

    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_train_scaled, y_train)
    ridge_pred = ridge.predict(X_val_scaled)

    results["ridge"] = {
        "MAE": mean_absolute_error(y_val, ridge_pred),
        "RMSE": np.sqrt(mean_squared_error(y_val, ridge_pred)),
        "R2": r2_score(y_val, ridge_pred),
    }

    return results


def create_mlp_pipeline(hidden_layer_sizes=(100, 50), alpha=0.0001, 
                        learning_rate_init=0.001, max_iter=500):
    """
    Create a scikit-learn pipeline with scaling and MLP
    
    Args:
        hidden_layer_sizes: Tuple of hidden layer sizes
        alpha: L2 regularization parameter
        learning_rate_init: Initial learning rate
        max_iter: Maximum iterations
        
    Returns:
        Pipeline: Scikit-learn pipeline
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation='relu',
            solver='adam',
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
            verbose=False
        ))
    ])
    
    return pipeline


def tune_hyperparameters(X_train, y_train, n_splits=3):
    """
    Tune MLP hyperparameters using TimeSeriesSplit
    
    Args:
        X_train: Training features
        y_train: Training target
        n_splits: Number of time series CV splits
        
    Returns:
        tuple: Best model and best parameters
    """
    # Define parameter grid
    param_grid = {
        'mlp__hidden_layer_sizes': [(50,), (100,), (100, 50), (150, 75)],
        'mlp__alpha': [0.0001, 0.001, 0.01],
        'mlp__learning_rate_init': [0.001, 0.003, 0.01]
    }
    
    # Create base pipeline
    base_pipeline = create_mlp_pipeline()
    
    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Grid search
    print("Starting hyperparameter tuning...")
    grid_search = GridSearchCV(
        base_pipeline,
        param_grid,
        cv=tscv,
        scoring='neg_mean_absolute_error',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV score (MAE): {-grid_search.best_score_:.2f}")
    
    return grid_search.best_estimator_, grid_search.best_params_


def train_final_model(X_train, X_val, y_train, y_val, best_params=None):
    """
    Train final model with best parameters on train+val data
    
    Args:
        X_train, X_val: Feature matrices
        y_train, y_val: Target vectors
        best_params: Best parameters from tuning (optional)
        
    Returns:
        Pipeline: Trained model
    """
    if best_params is None:
        # Use default parameters
        model = create_mlp_pipeline(
            hidden_layer_sizes=(100, 50),
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=500
        )
    else:
        # Extract parameters from best_params dict
        model = create_mlp_pipeline(
            hidden_layer_sizes=best_params.get('mlp__hidden_layer_sizes', (100, 50)),
            alpha=best_params.get('mlp__alpha', 0.001),
            learning_rate_init=best_params.get('mlp__learning_rate_init', 0.001),
            max_iter=500
        )
    
    # Combine train and validation for final training
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.hstack([y_train, y_val])
    
    print("Training final model on combined train+val data...")
    model.fit(X_combined, y_combined)
    
    return model


def save_model(model, filepath='models/mlp_sales_forecaster.pkl'):
    """
    Save trained model to disk
    
    Args:
        model: Trained model
        filepath: Path to save the model
    """
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath='models/mlp_sales_forecaster.pkl'):
    """
    Load trained model from disk
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Pipeline: Loaded model
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


if __name__ == "__main__":
    from data_load import load_data
    from features import create_all_features
    
    # Load and prepare data
    df = load_data()
    features_df = create_all_features(df)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test, dates = split_time_series(features_df)
    
    # Evaluate baselines
    print("\n=== Baseline Performance ===")
    baseline_results = evaluate_baseline(X_train, X_val, y_train, y_val)
    for name, metrics in baseline_results.items():
        print(f"\n{name.upper()}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.2f}")
    
    # Tune hyperparameters (use small grid for quick testing)
    best_model, best_params = tune_hyperparameters(X_train, y_train, n_splits=3)
    
    print("\n=== Model Training Complete ===")
