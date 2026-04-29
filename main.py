import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_exploration import explore_data, load_data
from data_preprocessing import preprocess_data
from model_training import train_all_models


def print_header(title):
    print("\n" + "="*70)
    print(f"{title:^70}")
    print("="*70)


def main():
    print_header("葡萄酒分类项目")
    
    print("\n项目说明:")
    print("-"*70)
    print("本项目使用sklearn的Wine数据集进行葡萄酒分类任务。")
    print("主要包含以下步骤:")
    print("  1. 数据探索 - 分析数据特征、分布和相关性")
    print("  2. 数据预处理 - 特征标准化、PCA降维可视化")
    print("  3. 模型训练 - KNN、SVM、随机森林模型")
    print("  4. 模型评估 - 分类报告、混淆矩阵、特征重要性")
    print("-"*70)
    
    print_header("步骤 1: 数据探索")
    X, y, target_names = load_data()
    feature_names = X.columns.tolist()
    
    from data_exploration import basic_info, plot_distributions, plot_correlation, plot_class_distribution
    basic_info(X, y, target_names)
    
    print("\n生成数据探索可视化图表...")
    plot_distributions(X, y, target_names)
    plot_correlation(X)
    plot_class_distribution(y, target_names)
    
    print_header("步骤 2: 数据预处理")
    preprocessed = preprocess_data(X, y, feature_names, target_names, n_pca_components=2)
    
    print_header("步骤 3 & 4: 模型训练与评估 (使用标准化原始数据)")
    results_original = train_all_models(
        preprocessed['X_train'],
        preprocessed['X_test'],
        preprocessed['y_train'],
        preprocessed['y_test'],
        target_names,
        feature_names
    )
    
    print_header("使用PCA降维后的数据训练模型 (对比)")
    pca_feature_names = [f'PC{i+1}' for i in range(2)]
    results_pca = train_all_models(
        preprocessed['X_train_pca'],
        preprocessed['X_test_pca'],
        preprocessed['y_train_pca'],
        preprocessed['y_test_pca'],
        target_names,
        pca_feature_names
    )
    
    print_header("项目完成总结")
    print("\n生成的图表文件:")
    print("-"*70)
    charts = [
        "feature_distributions.png     - 特征分布图",
        "correlation_heatmap.png       - 相关性热力图",
        "class_distribution.png        - 类别分布图",
        "pca_2d_visualization.png      - PCA 2D降维可视化",
        "pca_variance_analysis.png     - PCA方差分析",
        "confusion_matrix_knn.png      - KNN混淆矩阵",
        "confusion_matrix_svm.png      - SVM混淆矩阵",
        "confusion_matrix_random_forest.png - 随机森林混淆矩阵",
        "feature_importance.png        - 特征重要性图",
        "model_comparison.png          - 模型对比图"
    ]
    for chart in charts:
        print(f"  - {chart}")
    
    print("\n" + "="*70)
    print("葡萄酒分类项目完成！")
    print("="*70)
    
    return results_original, results_pca


if __name__ == "__main__":
    main()
