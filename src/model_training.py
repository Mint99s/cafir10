import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score, GridSearchCV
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


def train_knn(X_train, y_train, n_neighbors=5):
    print("\nTraining K-Nearest Neighbors (KNN) Model...")
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)
    return knn


def train_svm(X_train, y_train, C=1.0, kernel='rbf', random_state=42):
    print("\nTraining Support Vector Machine (SVM) Model...")
    svm = SVC(C=C, kernel=kernel, probability=True, random_state=random_state)
    svm.fit(X_train, y_train)
    return svm


def train_random_forest(X_train, y_train, n_estimators=100, max_depth=None, 
                         random_state=42):
    print("\nTraining Random Forest Model...")
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                 random_state=random_state)
    rf.fit(X_train, y_train)
    return rf


def evaluate_model(model, X_test, y_test, model_name, target_names_en):
    print("\n" + "="*70)
    print(f"{model_name} - MODEL EVALUATION")
    print("="*70)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print(f"\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=target_names_en)
    print(report)
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return {
        'y_pred': y_pred,
        'accuracy': accuracy,
        'classification_report': classification_report(y_test, y_pred, 
                                                        target_names=target_names_en, 
                                                        output_dict=True),
        'confusion_matrix': cm
    }


def plot_confusion_matrix(cm, target_names_en, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1 = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names_en, yticklabels=target_names_en,
                square=True, linewidths=0.5, ax=ax1,
                cbar_kws={"shrink": 0.7, "label": "Count"},
                annot_kws={"size": 14, "weight": "bold"})
    ax1.set_xlabel('Predicted Label', fontsize=11, fontweight='semibold')
    ax1.set_ylabel('True Label', fontsize=11, fontweight='semibold')
    ax1.set_title(f'{model_name} - Confusion Matrix (Counts)', 
                  fontsize=12, fontweight='semibold', pad=12)
    ax1.tick_params(axis='both', labelsize=10)
    
    ax2 = axes[1]
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=target_names_en, yticklabels=target_names_en,
                square=True, linewidths=0.5, ax=ax2,
                vmin=0, vmax=1,
                cbar_kws={"shrink": 0.7, "label": "Proportion"},
                annot_kws={"size": 12, "weight": "semibold"})
    ax2.set_xlabel('Predicted Label', fontsize=11, fontweight='semibold')
    ax2.set_ylabel('True Label', fontsize=11, fontweight='semibold')
    ax2.set_title(f'{model_name} - Confusion Matrix (Normalized)', 
                  fontsize=12, fontweight='semibold', pad=12)
    ax2.tick_params(axis='both', labelsize=10)
    
    fig.suptitle(f'{model_name} - Confusion Matrix Analysis', 
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    save_figure(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')


def plot_feature_importance(model, feature_names, model_name='Random Forest'):
    if not hasattr(model, 'feature_importances_'):
        print(f"\n{model_name} model does not support feature importance analysis")
        return
    
    feature_names_en = get_english_feature_names(feature_names)
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_importances = importances[indices]
    sorted_features = [feature_names_en[i] for i in indices]
    
    print("\n" + "="*70)
    print(f"{model_name} - FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    print(f"\nFeature Importance Ranking:")
    for i in range(len(feature_names)):
        print(f"  {i+1:2d}. {sorted_features[i]:<25} {sorted_importances[i]:.4f} ({sorted_importances[i]*100:.2f}%)")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    ax1.barh(range(len(sorted_features)), sorted_importances, 
             color=plt.cm.viridis(np.linspace(0, 1, len(sorted_features))),
             edgecolor='k', alpha=0.8)
    ax1.set_yticks(range(len(sorted_features)))
    ax1.set_yticklabels(sorted_features, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel('Importance Score', fontsize=11, fontweight='semibold')
    ax1.set_title('Feature Importance (Horizontal Bar)', 
                  fontsize=12, fontweight='semibold', pad=12)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    for i, v in enumerate(sorted_importances):
        ax1.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=8, fontweight='semibold')
    
    explode = [0.05 if i < 3 else 0 for i in range(len(sorted_features))]
    colors = plt.cm.tab20(np.linspace(0, 1, len(sorted_features)))
    
    wedges, texts, autotexts = ax2.pie(
        sorted_importances,
        labels=sorted_features,
        colors=colors,
        autopct=lambda pct: f'{pct:.1f}%' if pct > 5 else '',
        startangle=90,
        explode=explode,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5, 'alpha': 0.8},
        textprops={'fontsize': 8}
    )
    
    for autotext in autotexts:
        autotext.set_fontweight('bold')
        autotext.set_fontsize(8)
    
    ax2.axis('equal')
    ax2.set_title('Feature Importance (Pie Chart) - Top 3 Highlighted', 
                  fontsize=12, fontweight='semibold', pad=12)
    
    fig.suptitle(f'{model_name} - Feature Importance Analysis', 
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    save_figure('feature_importance.png')


def cross_validation_evaluation(model, X, y, cv=5, model_name='Model'):
    print("\n" + "="*70)
    print(f"{model_name} - CROSS-VALIDATION EVALUATION")
    print("="*70)
    
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print(f"\n{cv}-Fold Cross-Validation Accuracy:")
    for i, score in enumerate(scores):
        print(f"  Fold {i+1}: {score:.4f} ({score*100:.2f}%)")
    print(f"\nMean Accuracy: {np.mean(scores):.4f} ({np.mean(scores)*100:.2f}%)")
    print(f"Standard Deviation: {np.std(scores):.4f}")
    print(f"95% Confidence Interval: [{np.mean(scores) - 2*np.std(scores):.4f}, {np.mean(scores) + 2*np.std(scores):.4f}]")
    
    return scores


def compare_models(results):
    print("\n" + "="*70)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*70)
    
    print("\n" + "-"*80)
    print(f"{'Model':<18} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-"*80)
    
    for model_name, result in results.items():
        report = result['classification_report']
        accuracy = result['accuracy']
        precision = report['macro avg']['precision']
        recall = report['macro avg']['recall']
        f1 = report['macro avg']['f1-score']
        print(f"{model_name:<18} {accuracy:<12.4f} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f}")
    
    print("-"*80)
    
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    precisions = [results[name]['classification_report']['macro avg']['precision'] for name in model_names]
    recalls = [results[name]['classification_report']['macro avg']['recall'] for name in model_names]
    f1_scores = [results[name]['classification_report']['macro avg']['f1-score'] for name in model_names]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c'][:len(model_names)]
    
    metrics = [
        ('Accuracy', accuracies, axes[0], 0.95, 1.02),
        ('Precision (Macro Avg)', precisions, axes[1], 0.90, 1.02),
        ('Recall (Macro Avg)', recalls, axes[2], 0.90, 1.02),
        ('F1-Score (Macro Avg)', f1_scores, axes[3], 0.90, 1.02)
    ]
    
    for metric_name, metric_values, ax, ymin, ymax in metrics:
        bars = ax.bar(model_names, [v*100 for v in metric_values], 
                       color=colors, edgecolor='k', alpha=0.8, width=0.6)
        
        for bar, val in zip(bars, metric_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   f'{val*100:.2f}%', ha='center', va='bottom', 
                   fontsize=10, fontweight='bold')
        
        ax.set_ylabel(f'{metric_name} (%)', fontsize=11, fontweight='semibold')
        ax.set_title(f'{metric_name} Comparison', fontsize=12, fontweight='semibold', pad=10)
        ax.set_ylim(ymin*100 - 2, ymax*100 + 2)
        ax.grid(True, alpha=0.3, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='x', labelsize=10, rotation=15)
    
    fig.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    save_figure('model_comparison.png')


def train_all_models(X_train, X_test, y_train, y_test, target_names_en, feature_names):
    setup_plotting_style()
    
    print("\n" + "="*70)
    print("TRAINING ALL MODELS")
    print("="*70)
    
    knn = train_knn(X_train, y_train)
    svm = train_svm(X_train, y_train)
    rf = train_random_forest(X_train, y_train)
    
    results = {}
    
    print("\n" + "="*70)
    print("KNN - MODEL EVALUATION")
    print("="*70)
    results['KNN'] = evaluate_model(knn, X_test, y_test, 'KNN', target_names_en)
    plot_confusion_matrix(results['KNN']['confusion_matrix'], target_names_en, 'KNN')
    
    print("\n" + "="*70)
    print("SVM - MODEL EVALUATION")
    print("="*70)
    results['SVM'] = evaluate_model(svm, X_test, y_test, 'SVM', target_names_en)
    plot_confusion_matrix(results['SVM']['confusion_matrix'], target_names_en, 'SVM')
    
    print("\n" + "="*70)
    print("RANDOM FOREST - MODEL EVALUATION")
    print("="*70)
    results['Random Forest'] = evaluate_model(rf, X_test, y_test, 'Random Forest', target_names_en)
    plot_confusion_matrix(results['Random Forest']['confusion_matrix'], target_names_en, 'Random Forest')
    
    plot_feature_importance(rf, feature_names, 'Random Forest')
    
    compare_models(results)
    
    return {
        'models': {
            'KNN': knn,
            'SVM': svm,
            'Random Forest': rf
        },
        'results': results
    }


if __name__ == "__main__":
    from data_exploration import load_data
    from data_preprocessing import standardize_data, split_data
    
    X, y, target_names, target_names_en = load_data()
    X_scaled, _ = standardize_data(X)
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)
    
    train_all_models(X_train, X_test, y_train, y_test, target_names_en, X.columns.tolist())
