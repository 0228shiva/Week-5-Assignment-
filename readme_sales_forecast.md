# E-Commerce Sales Forecasting with Neural Networks

## Project Overview
This project implements a neural network-based sales forecasting system for e-commerce platforms using Multi-Layer Perceptron (MLP) regression. The goal is to predict short-horizon daily sales to support inventory management and marketing decisions for Zenith Electronics.

## Dataset Information

### Source
- **Dataset**: Synthetic Online Retail Data
- **File**: `synthetic_online_retail_data.csv`
- **Type**: Tabular time-series data
- **Size**: 1,000 transactions over 365 days (March 19, 2024 - March 19, 2025)
- **Granularity**: Daily sales aggregation from transaction-level data

### Dataset Characteristics
- **Total Revenue**: $251,850.66
- **Average Daily Sales**: $736.41 (σ = $464.57)
- **Date Gaps**: 24 missing dates
- **Product Categories**: 5 (Electronics, Sports & Outdoors, Books & Stationery, Fashion, Home & Living)
- **Features**: Customer demographics, product details, pricing, reviews, payment methods



## How to Run

### Option 1: Complete Pipeline 
Run the entire workflow from data loading to evaluation:
```bash
python src/main_orchestrator.py
```

This will:
1. Load and validate the dataset
2. Engineer 23 time-series features
3. Split data chronologically (70% train, 15% val, 15% test)
4. Train baseline models (Naive and Ridge)
5. Tune MLP hyperparameters using TimeSeriesSplit
6. Train final model on train+validation data
7. Evaluate on held-out test set
8. Generate visualizations and reports


## Key Design Decisions

### 1. Feature Engineering Strategy
**Calendar Features**: Day of week, month, week of year, quarter, weekend flag
- *Rationale*: Captures weekly and seasonal patterns observed in EDA

**Lag Features**: Sales at t-1, t-7, t-14
- *Rationale*: Previous day (t-1) for short-term momentum, t-7 for weekly seasonality, t-14 for extended patterns

**Rolling Statistics**: 7-day, 14-day, 28-day windows (mean, std, median)
- *Rationale*: Smooth out noise and capture trend information at multiple time scales

**Leakage Prevention**: All rolling/lag features use `.shift(1)` to ensure only past information is used

### 2. Data Split Strategy
- **Temporal Split**: 70% train, 15% validation, 15% test (no shuffling)
- **Rationale**: Preserves time order to prevent look-ahead bias; realistic simulation of production forecasting

### 3. Model Architecture
**Selected Architecture**: 2-layer MLP with (100, 50) hidden units
- **Activation**: ReLU for non-linearity
- **Regularization**: L2 penalty (alpha=0.01) + early stopping
- **Optimization**: Adam solver with learning rate 0.01

**Hyperparameter Tuning**:
- Used TimeSeriesSplit (3 folds) for cross-validation
- Grid search over: hidden_layer_sizes, alpha, learning_rate_init
- Best parameters selected by minimizing validation MAE

### 4. Preprocessing Pipeline
- **Scaling**: StandardScaler for all numeric features (fitted on train only)
- **Categorical Encoding**: OneHotEncoder for categorical features (if present)
- **Pipeline**: sklearn Pipeline ensures leakage-free transform application

## Results Summary

### Model Performance (Test Set)

| Metric | Naive Baseline | Ridge Baseline | **MLP Model** |
|--------|----------------|----------------|---------------|
| MAE    | 513.91         | 346.31         | **141.99**    |
| RMSE   | 663.71         | 419.12         | **189.52**    |
| R²     | -0.88          | 0.25           | **0.8773**    |
| MAPE   | N/A            | N/A            | **68.78%**    |

### Key Findings

**Strong Performance**: MLP achieves R² of 0.877, explaining 87.7% of sales variance

**Significant Improvement**: 59% reduction in MAE compared to Ridge baseline (346.31 → 141.99)

**Practical Accuracy**: Average prediction error of $142 on daily sales averaging $736

**High MAPE**: 68.78% MAPE indicates challenges with low-sales days (percentage errors amplified)

### Business Implications

**Inventory Planning**: Model provides reliable 1-day ahead forecasts to optimize stock levels and reduce holding costs

**Marketing Optimization**: Predicted demand spikes enable targeted promotional campaigns

**Risk Management**: R² of 0.877 means ~12% of variance remains unexplained—conservative buffer stock recommended



## Outputs Generated

All outputs are saved in the `figures/` directory:
- `predictions_vs_actual.png` - Time series comparison
- `residual_distribution.png` - Error analysis
- `scatter_pred_vs_actual.png` - Prediction accuracy scatter plot
- `forecast_report.txt` - Detailed metrics report
- `model_comparison.csv` - Baseline vs MLP comparison

Trained model saved at: `models/mlp_sales_forecaster.pkl`
