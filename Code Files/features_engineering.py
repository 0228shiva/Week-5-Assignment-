"""
Feature engineering module for sales forecasting
Creates calendar, lag, and rolling features without data leakage
"""

import pandas as pd
import numpy as np


def aggregate_daily_sales(df):
    """
    Aggregate transaction data to daily sales
    
    Args:
        df: Raw transaction dataframe
        
    Returns:
        pd.DataFrame: Daily aggregated sales with additional features
    """
    # Group by date and aggregate
    daily_df = df.groupby('customer_order_date').agg({
        'price': ['sum', 'mean', 'count'],
        'quantity': 'sum',
        'review_score': 'mean',
        'age': 'mean'
    }).reset_index()
    
    # Flatten column names
    daily_df.columns = [
        'date', 'total_sales', 'avg_price', 'num_orders',
        'total_quantity', 'avg_review', 'avg_customer_age'
    ]
    
    # Create a complete date range to fill gaps
    date_range = pd.date_range(
        start=daily_df['date'].min(),
        end=daily_df['date'].max(),
        freq='D'
    )
    
    # Reindex to include all dates
    daily_df = daily_df.set_index('date').reindex(date_range, fill_value=0)
    daily_df.index.name = 'date'
    daily_df = daily_df.reset_index()
    
    return daily_df


def create_calendar_features(df):
    """
    Create calendar-based features
    
    Args:
        df: Dataframe with 'date' column
        
    Returns:
        pd.DataFrame: Dataframe with calendar features added
    """
    df = df.copy()
    
    # Day of week (0=Monday, 6=Sunday)
    df['day_of_week'] = df['date'].dt.dayofweek
    
    # Weekend flag
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Month
    df['month'] = df['date'].dt.month
    
    # Week of year
    df['week_of_year'] = df['date'].dt.isocalendar().week
    
    # Day of month
    df['day_of_month'] = df['date'].dt.day
    
    # Quarter
    df['quarter'] = df['date'].dt.quarter
    
    return df


def create_lag_features(df, target_col='total_sales', lags=[1, 7, 14]):
    """
    Create lagged features from target variable
    
    Args:
        df: Input dataframe
        target_col: Column to create lags from
        lags: List of lag periods
        
    Returns:
        pd.DataFrame: Dataframe with lag features added
    """
    df = df.copy()
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    return df


def create_rolling_features(df, target_col='total_sales', windows=[7, 14, 28]):
    """
    Create rolling window statistics
    
    Args:
        df: Input dataframe
        target_col: Column to calculate rolling stats from
        windows: List of window sizes
        
    Returns:
        pd.DataFrame: Dataframe with rolling features added
    """
    df = df.copy()
    
    for window in windows:
        # Rolling mean
        df[f'{target_col}_rolling_mean_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).mean()
        )
        
        # Rolling standard deviation
        df[f'{target_col}_rolling_std_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).std()
        )
        
        # Rolling median
        df[f'{target_col}_rolling_median_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).median()
        )
    
    return df


def create_all_features(df, target_col='total_sales'):
    """
    Create all features for the model
    
    Args:
        df: Raw transaction dataframe
        target_col: Target variable name
        
    Returns:
        pd.DataFrame: Fully engineered feature dataframe
    """
    # Aggregate to daily level
    print("Aggregating to daily sales...")
    daily_df = aggregate_daily_sales(df)
    
    # Create calendar features
    print("Creating calendar features...")
    daily_df = create_calendar_features(daily_df)
    
    # Create lag features
    print("Creating lag features (1, 7, 14 days)...")
    daily_df = create_lag_features(daily_df, target_col, lags=[1, 7, 14])
    
    # Create rolling features
    print("Creating rolling features (7, 14, 28 days)...")
    daily_df = create_rolling_features(daily_df, target_col, windows=[7, 14, 28])
    
    # Drop rows with NaN values (due to lag/rolling calculations)
    print(f"Rows before dropping NaN: {len(daily_df)}")
    daily_df = daily_df.dropna()
    print(f"Rows after dropping NaN: {len(daily_df)}")
    
    return daily_df


if __name__ == "__main__":
    from data_load import load_data
    
    # Test feature engineering
    df = load_data()
    features_df = create_all_features(df)
    
    print("\n=== Feature Engineering Results ===")
    print(f"Final dataset shape: {features_df.shape}")
    print(f"\nColumns created: {list(features_df.columns)}")
    print(f"\nFirst few rows:")
    print(features_df.head())
    print(f"\nSummary statistics:")
    print(features_df.describe())
