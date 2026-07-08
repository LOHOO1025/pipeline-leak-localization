"""
Missing value detection and imputation for time series data.

Generates a complete regular-interval time index and fills missing
values using forward-fill, backward-fill, and linear interpolation.
"""

import pandas as pd
import numpy as np


def fill_missing_values(file_path, time_col='Time', value_col='Flow',
                        start_time='2025-01-01 00:00', end_time=None,
                        freq='5T', output_path=None):
    """
    Generate a complete time series index and fill missing values.

    Strategy:
        1. Forward-fill (limit=1) for leading gaps.
        2. Backward-fill (limit=1) for trailing gaps.
        3. Linear interpolation for middle gaps.

    Args:
        file_path:   Path to input Excel/CSV file.
        time_col:    Name of the datetime column.
        value_col:   Name of the value column to fill.
        start_time:  Start time for the complete index.
        end_time:    End time for the complete index. Auto-detected if None.
        freq:        Time frequency string (e.g., '5T' = 5 minutes, '1H' = 1 hour).
        output_path: Path to save the completed data. Auto-generated if None.

    Returns:
        DataFrame with complete time index and imputed values.
    """
    # Read data
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, parse_dates=[time_col])
    else:
        df = pd.read_excel(file_path, parse_dates=[time_col])

    # Set time index and sort
    df.set_index(time_col, inplace=True)
    df.sort_index(inplace=True)

    # Auto-detect end time if not provided
    if end_time is None:
        end_time = df.index.max().strftime('%Y-%m-%d %H:%M')

    # Generate complete time index
    full_index = pd.date_range(start=start_time, end=end_time, freq=freq)
    df_complete = df.reindex(full_index).rename_axis(time_col).reset_index()

    # Count missing before imputation
    missing_before = df_complete[value_col].isna().sum()
    print(f"Missing values before imputation: {missing_before}")

    # Impute: ffill -> bfill -> linear interpolation
    df_complete[value_col] = (
        df_complete[value_col]
        .fillna(method='ffill', limit=1)
        .fillna(method='bfill', limit=1)
        .interpolate(method='linear')
    )

    # Count remaining missing
    missing_after = df_complete[value_col].isna().sum()
    print(f"Missing values after imputation: {missing_after}")
    print(f"Filled {missing_before - missing_after} missing values")

    # Save
    if output_path is None:
        output_path = 'filled_data.xlsx'
    df_complete.to_excel(output_path, index=False)
    print(f"Results saved to: {output_path}")

    return df_complete


# ==================== Example Usage ====================
if __name__ == '__main__':
    df_filled = fill_missing_values(
        file_path='data/flow_data.xlsx',
        time_col='Time',
        value_col='Flow',
        start_time='2025-01-01 00:00',
        freq='5T'
    )
