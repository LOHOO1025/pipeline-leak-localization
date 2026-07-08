"""
Isolation Forest based anomaly detection for time series flow data.

Uses the Isolation Forest algorithm to identify anomalous flow values
that deviate from normal consumption patterns.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def detect_anomalies(file_path, time_col='time', value_col='flow',
                     contamination=0.005, n_estimators=250, random_state=42):
    """
    Detect anomalies in time series data using Isolation Forest.

    Args:
        file_path:     Path to Excel/CSV file with time series data.
        time_col:      Name of the datetime column.
        value_col:     Name of the value column to analyze.
        contamination: Expected proportion of anomalies (0.005 = 0.5%).
        n_estimators:  Number of trees in the Isolation Forest ensemble.
        random_state:  Random seed for reproducibility.

    Returns:
        df:            DataFrame with added 'anomaly' and 'is_anomaly' columns.
        anomalies:     Subset of df containing only anomalous rows.
    """
    # Read data
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    df[time_col] = pd.to_datetime(df[time_col])
    df.sort_values(by=time_col, inplace=True)

    # Isolation Forest
    data = df[value_col].values.reshape(-1, 1)
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        verbose=0
    )
    model.fit(data)
    df['anomaly'] = model.predict(data)
    df['is_anomaly'] = df['anomaly'] == -1

    anomalies = df[df['is_anomaly']]
    print(f"Detected {len(anomalies)} anomaly points "
          f"({len(anomalies) / len(df) * 100:.2f}% of total)")

    return df, anomalies


def plot_anomalies(df, anomalies, time_col='time', value_col='flow',
                   title='Time Series Anomaly Detection'):
    """
    Plot time series with anomaly points highlighted in red.

    Args:
        df:         Full DataFrame with time and value columns.
        anomalies:  Subset DataFrame of anomalous rows.
        time_col:   Name of the datetime column.
        value_col:  Name of the value column.
        title:      Plot title.
    """
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(15, 9))
    ax = plt.subplot(111)
    plt.subplots_adjust(bottom=0.25, top=0.92)

    ax.plot(df[time_col], df[value_col], label='Normal', linewidth=1.5)
    ax.scatter(anomalies[time_col], anomalies[value_col],
               color='red', s=60, label='Anomaly', zorder=10)

    plt.title(f'{title}\nDetected Anomalies: {len(anomalies)}',
              fontsize=16, pad=15)
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Flow Value', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(loc='upper left', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.gcf().autofmt_xdate()
    plt.tight_layout(pad=3.0)
    plt.show()


# ==================== Example Usage ====================
if __name__ == '__main__':
    file_path = 'data/flow_data.xlsx'
    df, anomalies = detect_anomalies(file_path, contamination=0.005)
    plot_anomalies(df, anomalies)
    df.to_excel('anomaly_detection_results.xlsx', index=False)
