import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine


def load_data():
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = pd.Series(wine.target, name='target')
    return X, y, wine.target_names


def basic_info(X, y, target_names):
    print("="*60)
    print("数据基本信息")
    print("="*60)
    print(f"\n数据集形状: {X.shape}")
    print(f"\n特征名称: {list(X.columns)}")
    print(f"\n类别名称: {target_names}")
    print(f"\n各类别样本数量:")
    print(y.value_counts().sort_index())
    print(f"\n数据前5行:")
    print(X.head())
    print(f"\n数据统计描述:")
    print(X.describe())
    print(f"\n缺失值检查:")
    print(X.isnull().sum())


def plot_distributions(X, y, target_names):
    plt.figure(figsize=(15, 10))
    
    n_features = X.shape[1]
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    
    for i, col in enumerate(X.columns):
        plt.subplot(n_rows, n_cols, i+1)
        for target in range(3):
            sns.histplot(X[y == target][col], label=target_names[target], 
                         alpha=0.5, kde=True, stat='density')
        plt.title(col, fontsize=10)
        plt.xlabel('')
        if i == 0:
            plt.legend()
    
    plt.tight_layout()
    plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n特征分布图已保存: feature_distributions.png")


def plot_correlation(X):
    plt.figure(figsize=(12, 10))
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', 
                fmt='.2f', square=True, linewidths=0.5)
    plt.title('特征相关性热力图', fontsize=14)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("相关性热力图已保存: correlation_heatmap.png")


def plot_class_distribution(y, target_names):
    plt.figure(figsize=(8, 6))
    counts = y.value_counts().sort_index()
    plt.bar([target_names[i] for i in counts.index], counts.values, 
            color=['steelblue', 'coral', 'forestgreen'])
    plt.title('类别分布', fontsize=14)
    plt.xlabel('葡萄酒类别', fontsize=12)
    plt.ylabel('样本数量', fontsize=12)
    
    for i, v in enumerate(counts.values):
        plt.text(i, v + 1, str(v), ha='center', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("类别分布图已保存: class_distribution.png")


def explore_data():
    X, y, target_names = load_data()
    
    basic_info(X, y, target_names)
    
    print("\n" + "="*60)
    print("生成可视化图表...")
    print("="*60)
    
    plot_distributions(X, y, target_names)
    plot_correlation(X)
    plot_class_distribution(y, target_names)
    
    return X, y, target_names


if __name__ == "__main__":
    explore_data()
