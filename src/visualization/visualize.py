# Visualization utilities
import seaborn as sns
import matplotlib.pyplot as plt

def plot_correlation(df):
    plt.figure(figsize=(10,8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.show()
