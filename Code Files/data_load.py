"""
Data loading module for e-commerce sales forecasting
Loads and performs initial data validation
"""

import pandas as pd
import numpy as np
from pathlib import Path


def load_data(filepath='synthetic_online_retail_data.csv'):
    """
    Load the e-commerce sales dataset
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    
    df = pd.read_csv(filepath)

    # Convert existing date column
    df['customer_order_date'] = pd.to_datetime(df['order_date'])

    # Optional: drop original column to avoid confusion
    # df.drop(columns=['order_date'], inplace=True)

    # Sort by new unified date column
    df = df.sort_values('customer_order_date').reset_index(drop=True)

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Date range: {df['customer_order_date'].min()} → {df['customer_order_date'].max()}")

    return df



def validate_data(df):
    """
    Perform basic data validation checks
    
    Args:
        df: Input dataframe
        
    Returns:
        dict: Validation results
    """
    validation_results = {
        'total_rows': len(df),
        'missing_values': df.isnull().sum().to_dict(),
        'date_gaps': check_date_gaps(df),
        'outliers': detect_outliers(df)
    }
    
    return validation_results


def check_date_gaps(df):
    """
    Check for gaps in the date sequence
    
    Args:
        df: Input dataframe with 'customer_order_date' column
        
    Returns:
        int: Number of missing dates
    """
    date_range = pd.date_range(
        start=df['customer_order_date'].min(),
        end=df['customer_order_date'].max(),
        freq='D'
    )
    
    existing_dates = df['customer_order_date'].dt.date.unique()
    expected_dates = date_range.date
    
    missing_dates = len(set(expected_dates) - set(existing_dates))
    
    return missing_dates


def detect_outliers(df, column='price', threshold=3):
    """
    Detect outliers using z-score method
    
    Args:
        df: Input dataframe
        column: Column to check for outliers
        threshold: Z-score threshold (default: 3)
        
    Returns:
        int: Number of outliers detected
    """
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    outliers = (z_scores > threshold).sum()
    
    return outliers


if __name__ == "__main__":
    # Test the module
    df = load_data()
    validation = validate_data(df)
    
    print("\n=== Validation Results ===")
    print(f"Total rows: {validation['total_rows']}")
    print(f"Date gaps: {validation['date_gaps']} missing dates")
    print(f"Price outliers: {validation['outliers']}")
    print("\nMissing values:")
    for col, count in validation['missing_values'].items():
        if count > 0:
            print(f"  {col}: {count}")
