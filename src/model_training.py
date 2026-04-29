import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score, GridSearchCV


def train_knn(X_train, y_train, n_neighbors=5):
    print("\n训练K近邻 (KNN) 模型...")
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)
    return knn


def train_svm(X_train, y_train, C=1.0, kernel='rbf', random_state=42):
    print("\n训练支持向量机 (SVM) 模型...")
    svm = SVC(C=C, kernel=kernel, probability=True, random_state=random_state)
    svm.fit(X_train, y_train)
    return svm


def train_random_forest(X_train, y_train, n_estimators=100, max_depth=None, 
                         random_state=42):
    print("\n训练随机森林 (Random Forest) 模型...")
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                 random_state=random_state)
    rf.fit(X_train, y_train)
    return rf


def evaluate_model(model, X_test, y_test, model_name, target_names):
    print("\n" + "="*60)
    print(f"{model_name} 模型评估")
    print("="*60)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print(f"\n分类报告:")
    report = classification_report(y_test, y_pred, target_names=target_names)
    print(report)
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n混淆矩阵:")
    print(cm)
    
    return {
        'y_pred': y_pred,
        'accuracy': accuracy,
        'classification_report': classification_report(y_test, y_pred, 
                                                        target_names=target_names, 
                                                        output_dict=True),
        'confusion_matrix': cm
    }


def plot_confusion_matrix(cm, target_names, model_name):
    plt.figure(figsize=(8, 6))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.title(f'{model_name} - 混淆矩阵 (归一化)', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png', 
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵图已保存: confusion_matrix_{model_name.lower().replace(' ', '_')}.png")


def plot_feature_importance(model, feature_names, model_name='Random Forest'):
    if not hasattr(model, 'feature_importances_'):
        print(f"\n{model_name} 模型不支持特征重要性分析")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n" + "="*60)
    print(f"{model_name} 特征重要性分析")
    print("="*60)
    print(f"\n特征重要性排序:")
    for i in range(len(feature_names)):
        print(f"  {i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
    
    plt.figure(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_names)))
    
    plt.bar(range(len(feature_names)), importances[indices], 
            color=colors[indices], edgecolor='k', alpha=0.7)
    plt.xticks(range(len(feature_names)), 
               [feature_names[i] for i in indices], 
               rotation=45, ha='right', fontsize=10)
    plt.xlabel('特征', fontsize=12)
    plt.ylabel('重要性', fontsize=12)
    plt.title(f'{model_name} - 特征重要性', fontsize=14)
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n特征重要性图已保存: feature_importance.png")


def cross_validation_evaluation(model, X, y, cv=5, model_name='Model'):
    print("\n" + "="*60)
    print(f"{model_name} 交叉验证评估")
    print("="*60)
    
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print(f"\n{cv}折交叉验证准确率:")
    for i, score in enumerate(scores):
        print(f"  第 {i+1} 折: {score:.4f} ({score*100:.2f}%)")
    print(f"\n平均准确率: {np.mean(scores):.4f} ({np.mean(scores)*100:.2f}%)")
    print(f"标准差: {np.std(scores):.4f}")
    
    return scores


def compare_models(results):
    print("\n" + "="*60)
    print("模型性能对比")
    print("="*60)
    
    print("\n" + "-"*60)
    print(f"{'模型':<15} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10}")
    print("-"*60)
    
    for model_name, result in results.items():
        report = result['classification_report']
        accuracy = result['accuracy']
        precision = report['macro avg']['precision']
        recall = report['macro avg']['recall']
        f1 = report['macro avg']['f1-score']
        print(f"{model_name:<15} {accuracy:<10.4f} {precision:<10.4f} {recall:<10.4f} {f1:<10.4f}")
    
    print("-"*60)
    
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    plt.figure(figsize=(10, 6))
    colors = ['steelblue', 'coral', 'forestgreen'][:len(model_names)]
    
    bars = plt.bar(model_names, [acc*100 for acc in accuracies], 
                   color=colors, edgecolor='k', alpha=0.7, width=0.6)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc*100:.2f}%', ha='center', va='bottom', fontsize=11)
    
    plt.ylim(0, 110)
    plt.xlabel('模型', fontsize=12)
    plt.ylabel('准确率 (%)', fontsize=12)
    plt.title('模型性能对比', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n模型对比图已保存: model_comparison.png")


def train_all_models(X_train, X_test, y_train, y_test, target_names, feature_names):
    print("\n" + "="*60)
    print("开始训练所有模型")
    print("="*60)
    
    knn = train_knn(X_train, y_train)
    svm = train_svm(X_train, y_train)
    rf = train_random_forest(X_train, y_train)
    
    results = {}
    
    print("\n" + "="*60)
    print("KNN 模型评估")
    print("="*60)
    results['KNN'] = evaluate_model(knn, X_test, y_test, 'KNN', target_names)
    plot_confusion_matrix(results['KNN']['confusion_matrix'], target_names, 'KNN')
    
    print("\n" + "="*60)
    print("SVM 模型评估")
    print("="*60)
    results['SVM'] = evaluate_model(svm, X_test, y_test, 'SVM', target_names)
    plot_confusion_matrix(results['SVM']['confusion_matrix'], target_names, 'SVM')
    
    print("\n" + "="*60)
    print("Random Forest 模型评估")
    print("="*60)
    results['Random Forest'] = evaluate_model(rf, X_test, y_test, 'Random Forest', target_names)
    plot_confusion_matrix(results['Random Forest']['confusion_matrix'], target_names, 'Random Forest')
    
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
    
    X, y, target_names = load_data()
    X_scaled, _ = standardize_data(X)
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)
    
    train_all_models(X_train, X_test, y_train, y_test, target_names, X.columns.tolist())
