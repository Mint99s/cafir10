import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
try:
    from .visualization_utils import (
        setup_plotting_style, save_figure, 
        get_english_feature_names, get_english_class_names
    )
except ImportError:
    from visualization_utils import (
        setup_plotting_style, save_figure, 
        get_english_feature_names, get_english_class_names
    )


def load_data():
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = pd.Series(wine.target, name='target')
    target_names_en = ['Class 1', 'Class 2', 'Class 3']
    return X, y, wine.target_names, target_names_en


def basic_info(X, y, target_names, target_names_en):
    print("="*70)
    print("DATA EXPLORATION")
    print("="*70)
    print(f"\nDataset shape: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"\nFeature names:")
    for i, (orig, en) in enumerate(zip(X.columns, get_english_feature_names(X.columns))):
        print(f"  {i+1}. {en} ({orig})")
    print(f"\nClass names: {target_names_en} (original: {list(target_names)})")
    print(f"\nSamples per class:")
    counts = y.value_counts().sort_index()
    for idx, count in enumerate(counts.values):
        print(f"  {target_names_en[idx]}: {count} samples")
    print(f"\nFirst 5 rows of data:")
    print(X.head())
    print(f"\nDescriptive statistics:")
    print(X.describe().round(4))
    print(f"\nMissing values check:")
    missing = X.isnull().sum()
    if missing.sum() == 0:
        print("  No missing values found")
    else:
        print(missing[missing > 0])


def plot_distributions(X, y, target_names_en):
    feature_names_en = get_english_feature_names(X.columns)
    
    n_features = X.shape[1]
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 12))
    axes = axes.flatten()
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, (col, col_en) in enumerate(zip(X.columns, feature_names_en)):
        ax = axes[i]
        
        for target in range(3):
            data = X[y == target][col]
            sns.histplot(data, label=target_names_en[target], 
                        alpha=0.6, kde=True, stat='density',
                        color=colors[target], ax=ax, bins=15,
                        edgecolor='white', linewidth=0.5)
        
        ax.set_title(col_en, fontsize=11, fontweight='semibold')
        ax.set_xlabel('')
        ax.set_ylabel('Density', fontsize=9)
        ax.tick_params(axis='both', labelsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        if i == 0:
            ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    fig.suptitle('Feature Distributions by Wine Class', 
                 fontsize=14, fontweight='bold', y=0.98)
    save_figure('feature_distributions.png')


def plot_correlation(X):
    feature_names_en = get_english_feature_names(X.columns)
    corr = X.corr()
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        cmap='RdBu_r',
        vmin=-1,
        vmax=1,
        center=0,
        fmt='.2f',
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.7, "label": "Correlation Coefficient"},
        annot_kws={"size": 9},
        xticklabels=feature_names_en,
        yticklabels=feature_names_en,
        ax=ax
    )
    
    ax.set_title('Feature Correlation Heatmap', 
                 fontsize=14, fontweight='bold', pad=20)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor', fontsize=10)
    plt.setp(ax.get_yticklabels(), fontsize=10)
    save_figure('correlation_heatmap.png')


def plot_class_distribution(y, target_names_en):
    counts = y.value_counts().sort_index()
    percentages = (counts.values / counts.sum() * 100).round(1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    ax1 = axes[0]
    bars = ax1.bar(target_names_en, counts.values, color=colors, 
                   edgecolor='k', alpha=0.8, width=0.6)
    
    for bar, count, pct in zip(bars, counts.values, percentages):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{count} ({pct}%)',
                ha='center', va='bottom', fontsize=11, fontweight='semibold')
    
    ax1.set_ylabel('Number of Samples', fontsize=12)
    ax1.set_title('Class Distribution (Count)', fontsize=13, fontweight='semibold')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.set_ylim(0, max(counts.values) * 1.15)
    
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        counts.values,
        labels=target_names_en,
        colors=colors,
        autopct='%1.1f%%',
        startangle=90,
        explode=[0.05, 0.05, 0.05],
        wedgeprops={'edgecolor': 'white', 'linewidth': 2},
        textprops={'fontsize': 11, 'fontweight': 'semibold'}
    )
    ax2.set_title('Class Distribution (Percentage)', fontsize=13, fontweight='semibold')
    ax2.axis('equal')
    
    fig.suptitle('Wine Dataset Class Distribution', fontsize=14, fontweight='bold', y=0.98)
    save_figure('class_distribution.png')


def explore_data():
    setup_plotting_style()
    
    X, y, target_names, target_names_en = load_data()
    
    basic_info(X, y, target_names, target_names_en)
    
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    plot_distributions(X, y, target_names_en)
    plot_correlation(X)
    plot_class_distribution(y, target_names_en)
    
    return X, y, target_names, target_names_en


if __name__ == "__main__":
    explore_data()
