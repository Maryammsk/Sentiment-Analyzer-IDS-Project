"""
Evaluation and Visualization Module
====================================
This module handles model evaluation visualization including:
- Confusion matrix
- Precision-Recall curves
- ROC curves
- Performance metrics visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, 
                            roc_curve, auc, precision_recall_curve)
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Class for comprehensive model evaluation and visualization.
    
    Methods:
    --------
    plot_confusion_matrix(y_test, y_pred, classes=None)
        Plot confusion matrix heatmap
    plot_classification_report(y_test, y_pred, classes=None)
        Plot classification report
    plot_roc_curve(y_test, y_pred_proba, classes=None)
        Plot ROC curve
    plot_precision_recall_curve(y_test, y_pred_proba, classes=None)
        Plot precision-recall curve
    generate_evaluation_report(y_test, y_pred, model_name)
        Generate comprehensive evaluation report
    """
    
    @staticmethod
    def plot_confusion_matrix(y_test, y_pred, classes=None, figsize=(8, 6)):
        """
        Plot confusion matrix heatmap.
        
        Parameters:
        -----------
        y_test : array-like
            True labels
        y_pred : array-like
            Predicted labels
        classes : list, optional
            Class names
        figsize : tuple
            Figure size
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes, 
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        return plt
    
    @staticmethod
    def plot_classification_report(y_test, y_pred, classes=None, figsize=(10, 6)):
        """
        Plot classification report metrics.
        
        Parameters:
        -----------
        y_test : array-like
            True labels
        y_pred : array-like
            Predicted labels
        classes : list, optional
            Class names
        figsize : tuple
            Figure size
        """
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        # Calculate metrics for each class
        if classes is None:
            classes = list(set(y_test))
        
        metrics = {
            'Precision': [],
            'Recall': [],
            'F1-Score': []
        }
        
        for cls in classes:
            y_test_binary = (y_test == cls).astype(int)
            y_pred_binary = (y_pred == cls).astype(int)
            
            metrics['Precision'].append(precision_score(y_test_binary, y_pred_binary, zero_division=0))
            metrics['Recall'].append(recall_score(y_test_binary, y_pred_binary, zero_division=0))
            metrics['F1-Score'].append(f1_score(y_test_binary, y_pred_binary, zero_division=0))
        
        # Plot
        df_metrics = pd.DataFrame(metrics, index=classes)
        
        fig, ax = plt.subplots(figsize=figsize)
        df_metrics.plot(kind='bar', ax=ax, width=0.8)
        plt.title('Classification Report by Class')
        plt.ylabel('Score')
        plt.xlabel('Class')
        plt.ylim([0, 1.1])
        plt.legend(loc='lower right')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        return plt
    
    @staticmethod
    def plot_roc_curve(y_test, y_pred_proba, classes=None, figsize=(8, 6)):
        """
        Plot ROC curve.
        
        Parameters:
        -----------
        y_test : array-like
            True labels
        y_pred_proba : array-like
            Predicted probabilities
        classes : list, optional
            Class names
        figsize : tuple
            Figure size
        """
        if y_pred_proba is None:
            print("Model does not support probability predictions (ROC curve not available)")
            return None
        
        plt.figure(figsize=figsize)
        
        # For binary classification
        if len(np.unique(y_test)) == 2:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
        else:
            # For multi-class
            for i in range(len(np.unique(y_test))):
                y_test_binary = (y_test == i).astype(int)
                fpr, tpr, _ = roc_curve(y_test_binary, y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)
                
                class_name = classes[i] if classes else f'Class {i}'
                plt.plot(fpr, tpr, lw=2, label=f'{class_name} (AUC = {roc_auc:.2f})')
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.tight_layout()
        
        return plt
    
    @staticmethod
    def plot_precision_recall_curve(y_test, y_pred_proba, classes=None, figsize=(8, 6)):
        """
        Plot precision-recall curve.
        
        Parameters:
        -----------
        y_test : array-like
            True labels
        y_pred_proba : array-like
            Predicted probabilities
        classes : list, optional
            Class names
        figsize : tuple
            Figure size
        """
        if y_pred_proba is None:
            print("Model does not support probability predictions")
            return None
        
        plt.figure(figsize=figsize)
        
        # For binary classification
        if len(np.unique(y_test)) == 2:
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
            
            plt.plot(recall, precision, color='blue', lw=2)
        else:
            # For multi-class
            for i in range(len(np.unique(y_test))):
                y_test_binary = (y_test == i).astype(int)
                precision, recall, _ = precision_recall_curve(y_test_binary, y_pred_proba[:, i])
                
                class_name = classes[i] if classes else f'Class {i}'
                plt.plot(recall, precision, lw=2, label=class_name)
            
            plt.legend(loc="best")
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.ylim([0.0, 1.05])
        plt.xlim([0.0, 1.0])
        plt.title('Precision-Recall Curve')
        plt.tight_layout()
        
        return plt


def generate_evaluation_report(model, X_test, y_test, model_name='Model', classes=None):
    """
    Generate comprehensive evaluation report.
    
    Parameters:
    -----------
    model : SentimentModel
        Trained model object
    X_test : array-like
        Test features
    y_test : array-like
        Test labels
    model_name : str
        Name of the model
    classes : list, optional
        Class names
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    print("\n" + "="*80)
    print(f"EVALUATION REPORT: {model_name}")
    print("="*80 + "\n")
    
    # Print classification report
    from sklearn.metrics import classification_report
    print("Classification Report:")
    print("-" * 80)
    print(classification_report(y_test, y_pred, target_names=classes))
    
    # Print scores
    print("\nPerformance Metrics:")
    print("-" * 80)
    print(f"Accuracy:  {model.scores.get('accuracy', 0):.4f}")
    print(f"Precision: {model.scores.get('precision', 0):.4f}")
    print(f"Recall:    {model.scores.get('recall', 0):.4f}")
    print(f"F1-Score:  {model.scores.get('f1', 0):.4f}")
    
    # Create visualizations
    evaluator = ModelEvaluator()
    
    # Confusion matrix
    fig1 = evaluator.plot_confusion_matrix(y_test, y_pred, classes=classes)
    fig1.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    
    # Classification report
    fig2 = evaluator.plot_classification_report(y_test, y_pred, classes=classes)
    fig2.savefig('classification_report.png', dpi=300, bbox_inches='tight')
    
    # ROC curve (if available)
    if y_pred_proba is not None:
        fig3 = evaluator.plot_roc_curve(y_test, y_pred_proba, classes=classes)
        if fig3:
            fig3.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
        
        # Precision-Recall curve
        fig4 = evaluator.plot_precision_recall_curve(y_test, y_pred_proba, classes=classes)
        if fig4:
            fig4.savefig('precision_recall_curve.png', dpi=300, bbox_inches='tight')
    
    print("\n[OK] Visualizations saved as PNG files")


if __name__ == "__main__":
    print("Evaluation Module")
    print("This module should be imported and used in the main pipeline.")
