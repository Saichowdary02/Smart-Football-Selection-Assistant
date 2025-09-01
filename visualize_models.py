import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_models_and_data():
    """Load trained models, scaler, and training data"""
    try:
        # Load models
        with open('models/logistic_regression_model.pkl', 'rb') as f:
            lr_model = pickle.load(f)
        
        with open('models/random_forest_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Load training data
        df = pd.read_csv('models/sample_training_data.csv')
        
        print("✅ Successfully loaded models and training data")
        return lr_model, rf_model, scaler, df
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return None, None, None, None

def prepare_data(df, scaler):
    """Prepare features and target for evaluation"""
    # Split features and target
    X = df[['Goals', 'Matches', 'Assists', 'Pass Accuracy', 'Tackles', 'Saves']].values
    y = df['Selected'].values
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    return X_scaled, y

def calculate_metrics(y_true, y_pred, y_prob, model_name):
    """Calculate comprehensive metrics for a model"""
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # Class-specific metrics
    precision_0 = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    precision_1 = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall_0 = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    recall_1 = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_0 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1_1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    
    # ROC AUC
    roc_auc = roc_auc_score(y_true, y_prob)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n📊 {model_name} Metrics:")
    print(f"   Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Overall Precision: {precision:.4f}")
    print(f"   Overall Recall: {recall:.4f}")
    print(f"   Overall F1-Score: {f1:.4f}")
    print(f"   ROC AUC Score: {roc_auc:.4f}")
    print(f"\n   Class 0 (Not Selected):")
    print(f"     Precision: {precision_0:.4f}")
    print(f"     Recall: {recall_0:.4f}")
    print(f"     F1-Score: {f1_0:.4f}")
    print(f"   Class 1 (Selected):")
    print(f"     Precision: {precision_1:.4f}")
    print(f"     Recall: {recall_1:.4f}")
    print(f"     F1-Score: {f1_1:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'cm': cm,
        'precision_0': precision_0,
        'precision_1': precision_1,
        'recall_0': recall_0,
        'recall_1': recall_1,
        'f1_0': f1_0,
        'f1_1': f1_1
    }

def plot_confusion_matrices(lr_metrics, rf_metrics):
    """Plot confusion matrices for both models"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Logistic Regression Confusion Matrix
    sns.heatmap(lr_metrics['cm'], annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Selected', 'Selected'],
                yticklabels=['Not Selected', 'Selected'],
                ax=ax1)
    ax1.set_title('Logistic Regression Confusion Matrix', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Predicted Label', fontsize=12)
    ax1.set_ylabel('True Label', fontsize=12)
    
    # Random Forest Confusion Matrix
    sns.heatmap(rf_metrics['cm'], annot=True, fmt='d', cmap='Greens',
                xticklabels=['Not Selected', 'Selected'],
                yticklabels=['Not Selected', 'Selected'],
                ax=ax2)
    ax2.set_title('Random Forest Confusion Matrix', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Predicted Label', fontsize=12)
    ax2.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_roc_curves(lr_metrics, rf_metrics, y_true, lr_probs, rf_probs):
    """Plot ROC curves for both models"""
    plt.figure(figsize=(10, 8))
    
    # Calculate ROC curves
    lr_fpr, lr_tpr, _ = roc_curve(y_true, lr_probs)
    rf_fpr, rf_tpr, _ = roc_curve(y_true, rf_probs)
    
    # Plot ROC curves
    plt.plot(lr_fpr, lr_tpr, color='blue', lw=2, 
             label=f'Logistic Regression (AUC = {lr_metrics["roc_auc"]:.3f})')
    plt.plot(rf_fpr, rf_tpr, color='green', lw=2, 
             label=f'Random Forest (AUC = {rf_metrics["roc_auc"]:.3f})')
    
    # Plot diagonal line
    plt.plot([0, 1], [0, 1], color='red', lw=1, linestyle='--', alpha=0.8)
    
    # Customize plot
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves Comparison', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Add AUC scores as text
    plt.text(0.6, 0.3, f'Logistic Regression AUC: {lr_metrics["roc_auc"]:.3f}', 
             fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    plt.text(0.6, 0.2, f'Random Forest AUC: {rf_metrics["roc_auc"]:.3f}', 
             fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))
    
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_metrics_comparison(lr_metrics, rf_metrics):
    """Plot comparison of key metrics between models"""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
    lr_values = [lr_metrics['accuracy'], lr_metrics['precision'], 
                 lr_metrics['recall'], lr_metrics['f1'], lr_metrics['roc_auc']]
    rf_values = [rf_metrics['accuracy'], rf_metrics['precision'], 
                 rf_metrics['recall'], rf_metrics['f1'], rf_metrics['roc_auc']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 8))
    bars1 = ax.bar(x - width/2, lr_values, width, label='Logistic Regression', 
                   color='skyblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, rf_values, width, label='Random Forest', 
                   color='lightgreen', alpha=0.8)
    
    # Customize plot
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),  # 3 points vertical offset
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
    
    add_labels(bars1)
    add_labels(bars2)
    
    plt.tight_layout()
    plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_class_metrics(lr_metrics, rf_metrics):
    """Plot class-specific metrics comparison"""
    classes = ['Not Selected (0)', 'Selected (1)']
    
    # Prepare data for plotting
    lr_precision = [lr_metrics['precision_0'], lr_metrics['precision_1']]
    lr_recall = [lr_metrics['recall_0'], lr_metrics['recall_1']]
    lr_f1 = [lr_metrics['f1_0'], lr_metrics['f1_1']]
    
    rf_precision = [rf_metrics['precision_0'], rf_metrics['precision_1']]
    rf_recall = [rf_metrics['recall_0'], rf_metrics['recall_1']]
    rf_f1 = [rf_metrics['f1_0'], rf_metrics['f1_1']]
    
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot bars for each metric
    ax.bar(x - width, lr_precision, width, label='LR Precision', color='lightcoral', alpha=0.8)
    ax.bar(x, lr_recall, width, label='LR Recall', color='lightblue', alpha=0.8)
    ax.bar(x + width, lr_f1, width, label='LR F1-Score', color='lightgreen', alpha=0.8)
    
    ax.bar(x - width + 0.1, rf_precision, width, label='RF Precision', color='coral', alpha=0.6)
    ax.bar(x + 0.1, rf_recall, width, label='RF Recall', color='steelblue', alpha=0.6)
    ax.bar(x + width + 0.1, rf_f1, width, label='RF F1-Score', color='forestgreen', alpha=0.6)
    
    # Customize plot
    ax.set_xlabel('Classes', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Class-Specific Metrics Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('class_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_detailed_report(lr_metrics, rf_metrics, y_true, lr_pred, rf_pred):
    """Save detailed classification report to text file"""
    with open('model_evaluation_report.txt', 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("SMART FOOTBALL SELECTION ASSISTANT - MODEL EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("MODEL PERFORMANCE SUMMARY\n")
        f.write("-" * 30 + "\n")
        f.write(f"Logistic Regression Overall Accuracy: {lr_metrics['accuracy']:.4f} ({lr_metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Random Forest Overall Accuracy: {rf_metrics['accuracy']:.4f} ({rf_metrics['accuracy']*100:.2f}%)\n\n")
        
        f.write("DETAILED METRICS\n")
        f.write("-" * 20 + "\n")
        f.write("Logistic Regression:\n")
        f.write(f"  Precision: {lr_metrics['precision']:.4f}\n")
        f.write(f"  Recall: {lr_metrics['recall']:.4f}\n")
        f.write(f"  F1-Score: {lr_metrics['f1']:.4f}\n")
        f.write(f"  ROC AUC: {lr_metrics['roc_auc']:.4f}\n\n")
        
        f.write("Random Forest:\n")
        f.write(f"  Precision: {rf_metrics['precision']:.4f}\n")
        f.write(f"  Recall: {rf_metrics['recall']:.4f}\n")
        f.write(f"  F1-Score: {rf_metrics['f1']:.4f}\n")
        f.write(f"  ROC AUC: {rf_metrics['roc_auc']:.4f}\n\n")
        
        f.write("CLASSIFICATION REPORTS\n")
        f.write("-" * 25 + "\n")
        f.write("Logistic Regression:\n")
        f.write(classification_report(y_true, lr_pred, target_names=['Not Selected', 'Selected']))
        f.write("\nRandom Forest:\n")
        f.write(classification_report(y_true, rf_pred, target_names=['Not Selected', 'Selected']))
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("Report generated successfully!\n")
        f.write("=" * 60 + "\n")
    
    print("📄 Detailed evaluation report saved to 'model_evaluation_report.txt'")

def main():
    """Main function to run all visualizations"""
    print("🚀 Starting Model Visualization and Evaluation...")
    print("=" * 50)
    
    # Load models and data
    lr_model, rf_model, scaler, df = load_models_and_data()
    
    if lr_model is None:
        print("❌ Failed to load models. Please ensure models are trained first.")
        return
    
    print(f"📊 Training data shape: {df.shape}")
    print(f"🎯 Target distribution: {df['Selected'].value_counts().to_dict()}")
    
    # Prepare data
    X_scaled, y_true = prepare_data(df, scaler)
    
    # Make predictions
    print("\n🔮 Making predictions...")
    lr_pred = lr_model.predict(X_scaled)
    rf_pred = rf_model.predict(X_scaled)
    
    lr_probs = lr_model.predict_proba(X_scaled)[:, 1]
    rf_probs = rf_model.predict_proba(X_scaled)[:, 1]
    
    # Calculate metrics
    print("\n📈 Calculating metrics...")
    lr_metrics = calculate_metrics(y_true, lr_pred, lr_probs, "Logistic Regression")
    rf_metrics = calculate_metrics(y_true, rf_pred, rf_probs, "Random Forest")
    
    # Generate visualizations
    print("\n🎨 Generating visualizations...")
    
    # 1. Confusion Matrices
    plot_confusion_matrices(lr_metrics, rf_metrics)
    
    # 2. ROC Curves
    plot_roc_curves(lr_metrics, rf_metrics, y_true, lr_probs, rf_probs)
    
    # 3. Metrics Comparison
    plot_metrics_comparison(lr_metrics, rf_metrics)
    
    # 4. Class-specific Metrics
    plot_class_metrics(lr_metrics, rf_metrics)
    
    # Save detailed report
    save_detailed_report(lr_metrics, rf_metrics, y_true, lr_pred, rf_pred)
    
    print("\n✅ All visualizations completed successfully!")
    print("📁 Generated files:")
    print("   - confusion_matrices.png")
    print("   - roc_curves.png") 
    print("   - metrics_comparison.png")
    print("   - class_metrics.png")
    print("   - model_evaluation_report.txt")

if __name__ == "__main__":
    main()
