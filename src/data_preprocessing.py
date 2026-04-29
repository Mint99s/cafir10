import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
try:
    from .visualization_utils import (
        setup_plotting_style, save_figure, 
        get_english_feature_names
    )
except ImportError:
    from visualization_utils import (
        setup_plotting_style, save_figure, 
        get_english_feature_names
    )


def standardize_data(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def perform_pca(X_scaled, n_components=2):
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca


def explain_variance_analysis(pca, feature_names):
    print("="*70)
    print("PCA VARIANCE ANALYSIS")
    print("="*70)
    
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    print(f"\nExplained Variance Ratio by Component:")
    for i, var in enumerate(explained_variance):
        print(f"  PC {i+1}: {var:.4f} ({var*100:.2f}%)")
    
    print(f"\nCumulative Explained Variance:")
    for i, cum_var in enumerate(cumulative_variance):
        print(f"  Top {i+1} PCs: {cum_var:.4f} ({cum_var*100:.2f}%)")
    
    if hasattr(pca, 'components_'):
        feature_names_en = get_english_feature_names(feature_names)
        print(f"\nTop Contributing Features to Each Principal Component:")
        for i, component in enumerate(pca.components_[:min(3, len(pca.components_))]):
            print(f"\n  PC {i+1}:")
            feature_contribution = sorted(zip(feature_names_en, component), 
                                          key=lambda x: abs(x[1]), reverse=True)
            for feat, contrib in feature_contribution[:5]:
                sign = '+' if contrib >= 0 else ''
                print(f"    {feat}: {sign}{contrib:.4f}")
    
    return explained_variance, cumulative_variance


def plot_pca_2d(X_pca, y, target_names_en, title='PCA Visualization (2D)'):
    fig, ax = plt.subplots(figsize=(12, 9))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    markers = ['o', 's', '^']
    
    for target in range(3):
        mask = y == target
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=colors[target], marker=markers[target],
                   label=target_names_en[target], alpha=0.7, s=100, 
                   edgecolors='k', linewidth=0.8)
    
    ax.set_xlabel('Principal Component 1', fontsize=12, fontweight='semibold')
    ax.set_ylabel('Principal Component 2', fontsize=12, fontweight='semibold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=11, framealpha=0.9, edgecolor='gray')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.5, linewidth=0.8)
    ax.axvline(x=0, color='gray', linestyle='-', alpha=0.5, linewidth=0.8)
    
    save_figure('pca_2d_visualization.png')


def plot_pca_3d(X_pca, y, target_names_en, title='PCA Visualization (3D)'):
    if X_pca.shape[1] < 3:
        print("  Skipping 3D plot: need at least 3 principal components")
        return
    
    fig = plt.figure(figsize=(14, 11))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    markers = ['o', 's', '^']
    
    for target in range(3):
        mask = y == target
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                  c=colors[target], marker=markers[target],
                  label=target_names_en[target], alpha=0.7, s=80, 
                  edgecolors='k', linewidth=0.5)
    
    ax.set_xlabel('PC 1', fontsize=10, fontweight='semibold')
    ax.set_ylabel('PC 2', fontsize=10, fontweight='semibold')
    ax.set_zlabel('PC 3', fontsize=10, fontweight='semibold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.2)
    
    ax.view_init(elev=30, azim=45)
    
    save_figure('pca_3d_visualization.png')


def plot_variance_ratio(explained_variance, cumulative_variance):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    n_components = len(explained_variance)
    pc_labels = [f'PC{i+1}' for i in range(n_components)]
    
    ax1.bar(range(1, n_components + 1), explained_variance * 100, 
            color='#1f77b4', edgecolor='k', alpha=0.7, width=0.6)
    ax1.set_xlabel('Principal Component', fontsize=11, fontweight='semibold')
    ax1.set_ylabel('Explained Variance (%)', fontsize=11, fontweight='semibold')
    ax1.set_title('Explained Variance by Principal Component', 
                  fontsize=13, fontweight='semibold', pad=12)
    ax1.set_xticks(range(1, n_components + 1))
    ax1.set_xticklabels(pc_labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    for i, v in enumerate(explained_variance * 100):
        if v > 1:
            ax1.text(i + 1, v + 0.5, f'{v:.1f}%', ha='center', 
                    va='bottom', fontsize=8, fontweight='semibold')
    
    ax2.plot(range(1, n_components + 1), cumulative_variance * 100, 
             'o-', color='#ff7f0e', markersize=10, linewidth=2.5, 
             markeredgecolor='k', markeredgewidth=0.8)
    ax2.set_xlabel('Number of Principal Components', fontsize=11, fontweight='semibold')
    ax2.set_ylabel('Cumulative Explained Variance (%)', fontsize=11, fontweight='semibold')
    ax2.set_title('Cumulative Explained Variance', fontsize=13, fontweight='semibold', pad=12)
    ax2.set_xticks(range(1, n_components + 1))
    ax2.set_xticklabels(range(1, n_components + 1))
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=95, color='red', linestyle='--', alpha=0.7, 
                label='95% Threshold', linewidth=1.5)
    ax2.axhline(y=90, color='darkred', linestyle=':', alpha=0.5,
                label='90% Threshold', linewidth=1.2)
    ax2.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax2.set_ylim(0, 105)
    ax2.fill_between(range(1, n_components + 1), cumulative_variance * 100, 
                     alpha=0.2, color='#ff7f0e')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    fig.suptitle('PCA Variance Analysis', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    save_figure('pca_variance_analysis.png')


def split_data(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\nDataset Split:")
    print(f"  Training set: {X_train.shape[0]} samples ({(1-test_size)*100:.0f}%)")
    print(f"  Test set: {X_test.shape[0]} samples ({test_size*100:.0f}%)")
    return X_train, X_test, y_train, y_test


def preprocess_data(X, y, feature_names, target_names_en, n_pca_components=2):
    setup_plotting_style()
    
    print("\n" + "="*70)
    print("DATA PREPROCESSING")
    print("="*70)
    
    print("\nPerforming feature standardization...")
    X_scaled, scaler = standardize_data(X)
    
    print(f"\nPerforming PCA dimensionality reduction (keeping {n_pca_components} components)...")
    X_pca, pca = perform_pca(X_scaled, n_components=n_pca_components)
    
    explain_variance_analysis(pca, feature_names)
    
    print("\n" + "="*70)
    print("GENERATING PCA VISUALIZATIONS")
    print("="*70)
    
    plot_pca_2d(X_pca, y, target_names_en)
    if n_pca_components >= 3:
        plot_pca_3d(X_pca, y, target_names_en)
    
    X_pca_full, pca_full = perform_pca(X_scaled, n_components=None)
    plot_variance_ratio(pca_full.explained_variance_ratio_,
                       np.cumsum(pca_full.explained_variance_ratio_))
    
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)
    X_train_pca, X_test_pca, y_train_pca, y_test_pca = split_data(X_pca, y)
    
    return {
        'X_scaled': X_scaled,
        'scaler': scaler,
        'X_pca': X_pca,
        'pca': pca,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_pca': X_train_pca,
        'X_test_pca': X_test_pca,
        'y_train_pca': y_train_pca,
        'y_test_pca': y_test_pca
    }


if __name__ == "__main__":
    from data_exploration import load_data
    X, y, target_names, target_names_en = load_data()
    preprocess_data(X, y, X.columns.tolist(), target_names_en)
