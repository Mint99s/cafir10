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
    print_header("WINE CLASSIFICATION PROJECT")
    
    print("\nProject Overview:")
    print("-"*70)
    print("This project performs wine classification using sklearn's Wine dataset.")
    print("Main steps:")
    print("  1. Data Exploration - Analyze features, distributions, and correlations")
    print("  2. Data Preprocessing - Feature standardization, PCA visualization")
    print("  3. Model Training - KNN, SVM, Random Forest models")
    print("  4. Model Evaluation - Classification reports, confusion matrices, feature importance")
    print("-"*70)
    
    print_header("STEP 1: DATA EXPLORATION")
    X, y, target_names, target_names_en = load_data()
    feature_names = X.columns.tolist()
    
    from data_exploration import basic_info, plot_distributions, plot_correlation, plot_class_distribution
    basic_info(X, y, target_names, target_names_en)
    
    print("\nGenerating data exploration visualizations...")
    plot_distributions(X, y, target_names_en)
    plot_correlation(X)
    plot_class_distribution(y, target_names_en)
    
    print_header("STEP 2: DATA PREPROCESSING")
    preprocessed = preprocess_data(X, y, feature_names, target_names_en, n_pca_components=2)
    
    print_header("STEP 3 & 4: MODEL TRAINING & EVALUATION (Standardized Original Data)")
    results_original = train_all_models(
        preprocessed['X_train'],
        preprocessed['X_test'],
        preprocessed['y_train'],
        preprocessed['y_test'],
        target_names_en,
        feature_names
    )
    
    print_header("MODEL TRAINING WITH PCA REDUCED DATA (For Comparison)")
    pca_feature_names = [f'PC{i+1}' for i in range(2)]
    results_pca = train_all_models(
        preprocessed['X_train_pca'],
        preprocessed['X_test_pca'],
        preprocessed['y_train_pca'],
        preprocessed['y_test_pca'],
        target_names_en,
        pca_feature_names
    )
    
    print_header("PROJECT COMPLETION SUMMARY")
    print("\nGenerated Visualization Files:")
    print("-"*70)
    charts = [
        "feature_distributions.png           - Feature distributions by class",
        "correlation_heatmap.png             - Feature correlation heatmap",
        "class_distribution.png              - Class distribution (bar + pie)",
        "pca_2d_visualization.png            - PCA 2D visualization",
        "pca_variance_analysis.png           - PCA variance analysis",
        "confusion_matrix_knn.png            - KNN confusion matrix (count + normalized)",
        "confusion_matrix_svm.png            - SVM confusion matrix (count + normalized)",
        "confusion_matrix_random_forest.png  - Random Forest confusion matrix (count + normalized)",
        "feature_importance.png              - Feature importance (bar + pie)",
        "model_comparison.png                - Model comparison (4 metrics)"
    ]
    for chart in charts:
        print(f"  - {chart}")
    
    print("\n" + "="*70)
    print("WINE CLASSIFICATION PROJECT COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    return results_original, results_pca


if __name__ == "__main__":
    main()
