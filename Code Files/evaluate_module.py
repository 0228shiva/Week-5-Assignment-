"""
Model evaluation module
Calculates metrics and creates visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression metrics
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        dict: Dictionary of metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (Mean Absolute Percentage Error)
    # Avoid division by zero
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    }
    
    return metrics


def print_metrics(metrics, title="Model Performance"):
    """
    Print metrics in a formatted way
    
    Args:
        metrics: Dictionary of metrics
        title: Title to print
    """
    print(f"\n{'='*50}")
    print(f"{title:^50}")
    print(f"{'='*50}")
    print(f"MAE:   {metrics['MAE']:>10.2f}")
    print(f"RMSE:  {metrics['RMSE']:>10.2f}")
    print(f"R²:    {metrics['R2']:>10.4f}")
    print(f"MAPE:  {metrics['MAPE']:>10.2f}%")
    print(f"{'='*50}\n")


def plot_predictions_vs_actual(y_true, y_pred, dates, title="Predictions vs Actual",
                               save_path='figures/predictions_vs_actual.png'):
    """
    Create a time series plot comparing predictions and actual values
    
    Args:
        y_true: True values
        y_pred: Predicted values
        dates: Date array
        title: Plot title
        save_path: Path to save the figure
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(14, 6))
    plt.plot(dates, y_true, label='Actual', color='blue', alpha=0.7, linewidth=2)
    plt.plot(dates, y_pred, label='Predicted', color='red', alpha=0.7, linewidth=2)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Total Sales', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_residuals(y_true, y_pred, save_path='figures/residual_distribution.png'):
    """
    Create residual plots
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Path to save the figure
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residual histogram
    axes[0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Residuals', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Residual Distribution', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Residuals vs fitted
    axes[1].scatter(y_pred, residuals, alpha=0.5, edgecolors='black')
    axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicted Values', fontsize=12)
    axes[1].set_ylabel('Residuals', fontsize=12)
    axes[1].set_title('Residuals vs Fitted Values', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_scatter_pred_vs_actual(y_true, y_pred, 
                                save_path='figures/scatter_pred_vs_actual.png'):
    """
    Create scatter plot of predictions vs actual values
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Path to save the figure
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='black')
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Values', fontsize=12)
    plt.ylabel('Predicted Values', fontsize=12)
    plt.title('Predicted vs Actual Sales', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def create_comparison_table(baseline_metrics, model_metrics):
    """
    Create a comparison table of baseline vs model performance
    
    Args:
        baseline_metrics: Dictionary of baseline metrics
        model_metrics: Dictionary of model metrics
        
    Returns:
        pd.DataFrame: Comparison table
    """
    comparison = pd.DataFrame({
        'Naive Baseline': baseline_metrics.get('naive', {}),
        'Ridge Baseline': baseline_metrics.get('ridge', {}),
        'MLP Model': model_metrics
    }).T
    
    return comparison


def evaluate_model(model, X_test, y_test, dates_test, baseline_metrics=None):
    """
    Complete model evaluation pipeline
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        dates_test: Test dates
        baseline_metrics: Baseline metrics for comparison (optional)
        
    Returns:
        dict: Test metrics
    """
    print("Evaluating model on test set...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    test_metrics = calculate_metrics(y_test, y_pred)
    
    # Print metrics
    print_metrics(test_metrics, "Test Set Performance")
    
    # Create visualizations
    print("\nCreating visualizations...")
    plot_predictions_vs_actual(y_test, y_pred, dates_test, 
                              title="Test Set: Predictions vs Actual Sales")
    plot_residuals(y_test, y_pred)
    plot_scatter_pred_vs_actual(y_test, y_pred)
    
    # Comparison with baselines
    if baseline_metrics:
        print("\n=== Comparison with Baselines ===")
        comparison = create_comparison_table(baseline_metrics, test_metrics)
        print(comparison)
        
        # Save comparison
        comparison.to_csv('figures/model_comparison.csv')
        print("Saved: figures/model_comparison.csv")
    
    return test_metrics


def generate_forecast_report(metrics, save_path='figures/forecast_report.txt'):
    """
    Generate a text report of model performance
    
    Args:
        metrics: Dictionary of metrics
        save_path: Path to save the report
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("E-COMMERCE SALES FORECASTING MODEL - EVALUATION REPORT\n")
        f.write("="*60 + "\n\n")
        
        f.write("MODEL PERFORMANCE METRICS:\n")
        f.write("-" * 60 + "\n")
        f.write(f"Mean Absolute Error (MAE):        {metrics['MAE']:.2f}\n")
        f.write(f"Root Mean Squared Error (RMSE):   {metrics['RMSE']:.2f}\n")
        f.write(f"R-squared (R²):                   {metrics['R2']:.4f}\n")
        f.write(f"Mean Absolute Percentage Error:   {metrics['MAPE']:.2f}%\n")
        f.write("-" * 60 + "\n\n")
        
        f.write("INTERPRETATION:\n")
        f.write("-" * 60 + "\n")
        f.write(f"- On average, predictions are off by ${metrics['MAE']:.2f}\n")
        f.write(f"- Model explains {metrics['R2']*100:.1f}% of variance in sales\n")
        f.write(f"- Typical error is about {metrics['MAPE']:.1f}% of actual sales\n")
        f.write("\n")
    
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    from data_load import load_data
    from features import create_all_features
    from model_mlp import split_time_series, create_mlp_pipeline
    
    # Load and prepare data
    df = load_data()
    features_df = create_all_features(df)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test, dates = split_time_series(features_df)
    
    # Train a quick model for testing
    model = create_mlp_pipeline()
    model.fit(X_train, y_train)
    
    # Evaluate
    test_metrics = evaluate_model(model, X_test, y_test, dates['test'])
    
    # Generate report
    generate_forecast_report(test_metrics)
    
    print("\n=== Evaluation Complete ===")
