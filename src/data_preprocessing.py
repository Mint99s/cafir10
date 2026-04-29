import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


def standardize_data(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def perform_pca(X_scaled, n_components=2):
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca


def explain_variance_analysis(pca, feature_names):
    print("="*60)
    print("PCA方差分析")
    print("="*60)
    
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    print(f"\n各主成分解释方差比例:")
    for i, var in enumerate(explained_variance):
        print(f"  主成分 {i+1}: {var:.4f} ({var*100:.2f}%)")
    
    print(f"\n累计解释方差比例:")
    for i, cum_var in enumerate(cumulative_variance):
        print(f"  前 {i+1} 个主成分: {cum_var:.4f} ({cum_var*100:.2f}%)")
    
    if hasattr(pca, 'components_'):
        print(f"\n主成分载荷 (各特征对主成分的贡献):")
        for i, component in enumerate(pca.components_):
            print(f"\n  主成分 {i+1}:")
            feature_contribution = sorted(zip(feature_names, component), 
                                          key=lambda x: abs(x[1]), reverse=True)
            for feat, contrib in feature_contribution[:5]:
                print(f"    {feat}: {contrib:.4f}")
    
    return explained_variance, cumulative_variance


def plot_pca_2d(X_pca, y, target_names, title='PCA降维可视化 (2D)'):
    plt.figure(figsize=(10, 8))
    
    colors = ['steelblue', 'coral', 'forestgreen']
    markers = ['o', 's', '^']
    
    for target in range(3):
        mask = y == target
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=colors[target], marker=markers[target],
                   label=target_names[target], alpha=0.7, s=80, edgecolors='k')
    
    plt.xlabel('主成分 1', fontsize=12)
    plt.ylabel('主成分 2', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('pca_2d_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nPCA 2D可视化图已保存: pca_2d_visualization.png")


def plot_pca_3d(X_pca, y, target_names, title='PCA降维可视化 (3D)'):
    if X_pca.shape[1] < 3:
        print("主成分数量不足3个，无法绘制3D图")
        return
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['steelblue', 'coral', 'forestgreen']
    markers = ['o', 's', '^']
    
    for target in range(3):
        mask = y == target
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                  c=colors[target], marker=markers[target],
                  label=target_names[target], alpha=0.7, s=80, edgecolors='k')
    
    ax.set_xlabel('主成分 1', fontsize=11)
    ax.set_ylabel('主成分 2', fontsize=11)
    ax.set_zlabel('主成分 3', fontsize=11)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('pca_3d_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("PCA 3D可视化图已保存: pca_3d_visualization.png")


def plot_variance_ratio(explained_variance, cumulative_variance):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    n_components = len(explained_variance)
    
    ax1.bar(range(1, n_components + 1), explained_variance * 100, 
            color='steelblue', edgecolor='k', alpha=0.7)
    ax1.set_xlabel('主成分', fontsize=12)
    ax1.set_ylabel('解释方差比例 (%)', fontsize=12)
    ax1.set_title('各主成分解释方差', fontsize=14)
    ax1.set_xticks(range(1, n_components + 1))
    ax1.grid(True, alpha=0.3, axis='y')
    
    ax2.plot(range(1, n_components + 1), cumulative_variance * 100, 
             'o-', color='coral', markersize=10, linewidth=2)
    ax2.set_xlabel('主成分数量', fontsize=12)
    ax2.set_ylabel('累计解释方差比例 (%)', fontsize=12)
    ax2.set_title('累计解释方差', fontsize=14)
    ax2.set_xticks(range(1, n_components + 1))
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=95, color='red', linestyle='--', alpha=0.7, label='95% 阈值')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('pca_variance_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("方差分析图已保存: pca_variance_analysis.png")


def split_data(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n数据集划分:")
    print(f"  训练集: {X_train.shape[0]} 样本")
    print(f"  测试集: {X_test.shape[0]} 样本")
    return X_train, X_test, y_train, y_test


def preprocess_data(X, y, feature_names, target_names, n_pca_components=2):
    print("\n" + "="*60)
    print("数据预处理")
    print("="*60)
    
    print("\n进行特征标准化...")
    X_scaled, scaler = standardize_data(X)
    
    print(f"\n进行PCA降维 (保留{n_pca_components}个主成分)...")
    X_pca, pca = perform_pca(X_scaled, n_components=n_pca_components)
    
    explained_variance, cumulative_variance = explain_variance_analysis(pca, feature_names)
    
    print("\n" + "="*60)
    print("生成PCA可视化图表...")
    print("="*60)
    
    plot_pca_2d(X_pca, y, target_names)
    if n_pca_components >= 3:
        plot_pca_3d(X_pca, y, target_names)
    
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
    X, y, target_names = load_data()
    preprocess_data(X, y, X.columns.tolist(), target_names)
