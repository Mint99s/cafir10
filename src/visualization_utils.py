import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams


def setup_plotting_style():
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=1.1)
    
    rcParams['figure.figsize'] = (12, 8)
    rcParams['figure.dpi'] = 120
    rcParams['axes.titlesize'] = 14
    rcParams['axes.labelsize'] = 12
    rcParams['xtick.labelsize'] = 10
    rcParams['ytick.labelsize'] = 10
    rcParams['legend.fontsize'] = 10
    rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'sans-serif']
    rcParams['axes.unicode_minus'] = False
    rcParams['figure.autolayout'] = True
    
    custom_colors = {
        'class_0': '#1f77b4',
        'class_1': '#ff7f0e',
        'class_2': '#2ca02c',
        'primary': '#1f77b4',
        'secondary': '#ff7f0e',
        'accent': '#2ca02c'
    }
    
    return custom_colors


def save_figure(filename, dpi=150):
    plt.savefig(filename, dpi=dpi, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Saved: {filename}")


FEATURE_NAMES_EN = {
    'alcohol': 'Alcohol',
    'malic_acid': 'Malic Acid',
    'ash': 'Ash',
    'alcalinity_of_ash': 'Alcalinity of Ash',
    'magnesium': 'Magnesium',
    'total_phenols': 'Total Phenols',
    'flavanoids': 'Flavanoids',
    'nonflavanoid_phenols': 'Nonflavanoid Phenols',
    'proanthocyanins': 'Proanthocyanins',
    'color_intensity': 'Color Intensity',
    'hue': 'Hue',
    'od280/od315_of_diluted_wines': 'OD280/OD315',
    'proline': 'Proline'
}


def get_english_feature_name(feature):
    return FEATURE_NAMES_EN.get(feature, feature)


def get_english_feature_names(features):
    return [get_english_feature_name(f) for f in features]


CLASS_NAMES_EN = {
    'class_0': 'Class 1',
    'class_1': 'Class 2',
    'class_2': 'Class 3'
}


def get_english_class_name(class_name):
    return CLASS_NAMES_EN.get(class_name, class_name)


def get_english_class_names(class_names):
    return [get_english_class_name(c) for c in class_names]
