"""
Main orchestration script for e-commerce sales forecasting
Runs the complete ML pipeline from data loading to evaluation
"""

import sys
import warnings
warnings.filterwarnings('ignore')

from data_load import load_data, validate_data
from features_engineering import create_all_features
from model_mlp_code  import (split_time_series, evaluate_baseline, 
                       tune_hyperparameters, train_final_model, save_model)
from evaluate_module import evaluate_model, generate_forecast_report


def main(tune_hyperparams=True):
    """
    Main pipeline execution
    
    Args:
        tune_hyperparams: Whether to perform hyperparameter tuning (default: True)
    """
    print("\n" + "="*70)
    print("E-COMMERCE SALES FORECASTING WITH NEURAL NETWORKS")
    print("="*70 + "\n")
    
    # Step 1: Load Data
    print("STEP 1: Loading Data")
    print("-" * 70)
    try:
        df = load_data('synthetic_online_retail_data.csv')
    except FileNotFoundError:
        print("\nERROR: Dataset not found!")
        print("Please ensure 'synthetic_online_retail_data.csv' is in the 'data/raw/' folder")
        sys.exit(1)
    
    # Step 2: Validate Data
    print("\nSTEP 2: Data Validation")
    print("-" * 70)
    validation = validate_data(df)
    print(f"Total transactions: {validation['total_rows']}")
    print(f"Date gaps detected: {validation['date_gaps']}")
    print(f"Price outliers: {validation['outliers']}")
    df.info()
    # Step 3: Feature Engineering
    print("\nSTEP 3: Feature Engineering")
    print("-" * 70)
    features_df = create_all_features(df, target_col='total_sales')
    print(f"Engineered features: {features_df.shape[1] - 2} features created")  # -2 for date and target
    
    # Step 4: Split Data (Time-Aware)
    print("\nSTEP 4: Time-Aware Data Split")
    print("-" * 70)
    X_train, X_val, X_test, y_train, y_val, y_test, dates = split_time_series(
        features_df, target_col='total_sales', train_size=0.7, val_size=0.15
    )
    
    # Step 5: Baseline Models
    print("\nSTEP 5: Baseline Model Evaluation")
    print("-" * 70)
    baseline_metrics = evaluate_baseline(X_train, X_val, y_train, y_val)
    
    print("\nBaseline Performance on Validation Set:")
    for name, metrics in baseline_metrics.items():
        print(f"\n{name.upper()}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.2f}")
    
    # Step 6: Neural Network Model
    print("\nSTEP 6: Neural Network Model Training")
    print("-" * 70)
    
    if tune_hyperparams:
        print("Performing hyperparameter tuning with TimeSeriesSplit CV...")
        best_model, best_params = tune_hyperparameters(X_train, y_train, n_splits=3)
        
        print("\nTraining final model with best parameters...")
        final_model = train_final_model(X_train, X_val, y_train, y_val, best_params)
    else:
        print("Training model with default parameters...")
        from model_mlp import create_mlp_pipeline
        final_model = create_mlp_pipeline(
            hidden_layer_sizes=(100, 50),
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=500
        )
        # Train on train + val
        import numpy as np
        X_combined = np.vstack([X_train, X_val])
        y_combined = np.hstack([y_train, y_val])
        final_model.fit(X_combined, y_combined)
    
    # Step 7: Save Model
    print("\nSTEP 7: Saving Model")
    print("-" * 70)
    save_model(final_model, 'models/mlp_sales_forecaster.pkl')
    
    # Step 8: Final Evaluation on Test Set
    print("\nSTEP 8: Final Evaluation on Test Set")
    print("-" * 70)
    test_metrics = evaluate_model(
    final_model, X_test, y_test, dates[len(y_train) + len(y_val):], baseline_metrics
    )


    # Step 9: Generate Report
    print("\nSTEP 9: Generating Forecast Report")
    print("-" * 70)
    generate_forecast_report(test_metrics)
    
    # Summary
    print("\n" + "="*70)
    print("PIPELINE EXECUTION COMPLETE")
    print("="*70)
    print("\nSummary of Results:")
    print(f"  Test MAE:   {test_metrics['MAE']:.2f}")
    print(f"  Test RMSE:  {test_metrics['RMSE']:.2f}")
    print(f"  Test R²:    {test_metrics['R2']:.4f}")
    print(f"  Test MAPE:  {test_metrics['MAPE']:.2f}%")
    print("\nOutputs Generated:")
    print("  - Trained model: models/mlp_sales_forecaster.pkl")
    print("  - Visualizations: figures/*.png")
    print("  - Report: figures/forecast_report.txt")
    print("  - Comparison: figures/model_comparison.csv")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main(tune_hyperparams=True)
