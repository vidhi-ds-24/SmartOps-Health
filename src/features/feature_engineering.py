# Feature engineering utilities
import pandas as pd

def add_operational_features(df):
    # Example: create average wait time or efficiency ratio
    df['wait_efficiency'] = df['WaitTime'] / (df['Patients'] + 1)
    return df
