"""
Visualization Module for House Price Prediction
PRODIGY ML Track - Task 01

This module contains functions for creating various plots and visualizations
to analyze the house price prediction model performance and data insights.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def create_correlation_matrix(data, save_path=None):
    """
    Create a correlation matrix heatmap for the dataset.
    
    Args:
        data (pandas.DataFrame): Input dataset
        save_path (str): Path to save the plot (optional)
    """
    # Calculate correlation matrix
    corr_matrix = data.corr()
    
    # Create figure
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
                center=0, square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Correlation matrix saved to: {save_path}")
    
    plt.show()


def plot_actual_vs_predicted(y_true, y_pred, save_path=None):
    """
    Create a scatter plot of actual vs predicted values.
    
    Args:
        y_true (pandas.Series): True target values
        y_pred (numpy.ndarray): Predicted target values
        save_path (str): Path to save the plot (optional)
    """
    # Calculate R² score
    r2 = r2_score(y_true, y_pred)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Create scatter plot
    plt.scatter(y_true, y_pred, alpha=0.6, s=50)
    
    # Add perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    # Customize plot
    plt.xlabel('Actual House Prices ($)', fontsize=12, fontweight='bold')
    plt.ylabel('Predicted House Prices ($)', fontsize=12, fontweight='bold')
    plt.title(f'Actual vs Predicted House Prices\nR² = {r2:.4f}', 
              fontsize=14, fontweight='bold', pad=20)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add text box with metrics
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    textstr = f'MAE: ${mae:,.0f}\nRMSE: ${rmse:,.0f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Actual vs predicted plot saved to: {save_path}")
    
    plt.show()


def plot_feature_importance(model, save_path=None):
    """
    Create a bar plot of feature importance based on model coefficients.
    
    Args:
        model: Trained model with feature_importance method
        save_path (str): Path to save the plot (optional)
    """
    # Get feature importance
    importance_df = model.get_feature_importance()
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Create horizontal bar plot
    bars = plt.barh(range(len(importance_df)), importance_df['absolute_coefficient'])
    
    # Customize plot
    plt.yticks(range(len(importance_df)), importance_df['feature'])
    plt.xlabel('Absolute Coefficient Value', fontsize=12, fontweight='bold')
    plt.title('Feature Importance (Based on Model Coefficients)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + max(importance_df['absolute_coefficient']) * 0.01, 
                bar.get_y() + bar.get_height()/2, 
                f'${importance_df.iloc[i]["coefficient"]:,.0f}', 
                ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Feature importance plot saved to: {save_path}")
    
    plt.show()


def plot_residuals(y_true, y_pred, save_path=None):
    """
    Create residual plots for model diagnostics.
    
    Args:
        y_true (pandas.Series): True target values
        y_pred (numpy.ndarray): Predicted target values
        save_path (str): Path to save the plot (optional)
    """
    # Calculate residuals
    residuals = y_true - y_pred
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Residuals vs Predicted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.6, s=50)
    axes[0, 0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0, 0].set_xlabel('Predicted Values ($)', fontweight='bold')
    axes[0, 0].set_ylabel('Residuals ($)', fontweight='bold')
    axes[0, 0].set_title('Residuals vs Predicted Values', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Residuals histogram
    axes[0, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Residuals ($)', fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontweight='bold')
    axes[0, 1].set_title('Residuals Distribution', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot (Normality Check)', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Residuals vs Index
    axes[1, 1].plot(range(len(residuals)), residuals, 'o-', alpha=0.6)
    axes[1, 1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1, 1].set_xlabel('Observation Index', fontweight='bold')
    axes[1, 1].set_ylabel('Residuals ($)', fontweight='bold')
    axes[1, 1].set_title('Residuals vs Observation Index', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Residual Analysis', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Residual plots saved to: {save_path}")
    
    plt.show()


def create_comprehensive_visualization_report(data, model, y_true, y_pred, 
                                           train_metrics, test_metrics, save_dir='../results/'):
    """
    Create a comprehensive visualization report with all plots.
    
    Args:
        data (pandas.DataFrame): Original dataset
        model: Trained model
        y_true (pandas.Series): True target values
        y_pred (numpy.ndarray): Predicted target values
        train_metrics (dict): Training metrics
        test_metrics (dict): Testing metrics
        save_dir (str): Directory to save plots
    """
    print("🎨 Creating comprehensive visualization report...")
    
    # Create correlation matrix
    create_correlation_matrix(data, f"{save_dir}correlation_matrix.png")
    
    # Create actual vs predicted plot
    plot_actual_vs_predicted(y_true, y_pred, f"{save_dir}actual_vs_predicted.png")
    
    # Create residual plots
    plot_residuals(y_true, y_pred, f"{save_dir}residual_analysis.png")
    
    # Create feature importance plot
    plot_feature_importance(model, f"{save_dir}feature_importance.png")
    
    print("✅ All visualizations completed and saved!")


if __name__ == "__main__":
    # Test visualization functions with sample data
    from data_preprocessing import preprocess_pipeline
    from model import create_and_train_model
    
    # Load and preprocess data
    file_path = "data/house_data.csv"
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_pipeline(file_path)
    
    if X_train is not None:
        # Create and train model
        model, training_history, evaluation_results = create_and_train_model(
            X_train, X_test, y_train, y_test
        )
        
        # Create visualizations
        data = pd.read_csv(file_path)
        create_comprehensive_visualization_report(
            data, model, y_test, evaluation_results['predictions'],
            training_history['train_metrics'], evaluation_results['metrics']
        ) 