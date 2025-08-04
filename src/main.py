#!/usr/bin/env python3
"""
Main Script for House Price Prediction
PRODIGY ML Track - Task 01

This script runs the complete pipeline for house price prediction including:
- Data preprocessing
- Model training
- Evaluation
- Visualization
- Model persistence
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import preprocess_pipeline
from model import create_and_train_model
from visualization import create_comprehensive_visualization_report


def main():
    """
    Main function to run the complete house price prediction pipeline.
    """
    print("🏠 HOUSE PRICE PREDICTION - PRODIGY ML TRACK TASK 01")
    print("=" * 60)
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # Step 1: Data Preprocessing
    print("\n🚀 STEP 1: Data Preprocessing")
    print("-" * 40)
    
    file_path = "data/house_data.csv"
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_pipeline(file_path)
    
    if X_train is None:
        print("❌ Data preprocessing failed. Exiting...")
        return
    
    # Step 2: Model Training
    print("\n🤖 STEP 2: Model Training")
    print("-" * 40)
    
    model, training_history, evaluation_results = create_and_train_model(
        X_train, X_test, y_train, y_test,
        perform_cross_validation=True,
        perform_grid_search=False
    )
    
    # Step 3: Model Evaluation
    print("\n📊 STEP 3: Model Evaluation")
    print("-" * 40)
    
    # Calculate additional metrics
    y_pred = evaluation_results['predictions']
    residuals = evaluation_results['residuals']
    
    print(f"📈 Final Model Performance:")
    print(f"   • R² Score: {evaluation_results['metrics']['R²']:.4f}")
    print(f"   • MAE: ${evaluation_results['metrics']['MAE']:,.0f}")
    print(f"   • RMSE: ${evaluation_results['metrics']['RMSE']:,.0f}")
    print(f"   • MAPE: {evaluation_results['metrics']['MAPE']:.2f}%")
    
    # Step 4: Model Persistence
    print("\n💾 STEP 4: Model Persistence")
    print("-" * 40)
    
    # Create results directory if it doesn't exist
    os.makedirs("../results", exist_ok=True)
    
    # Save model
    model.save_model("../results/house_price_model.joblib")
    
    # Step 5: Visualization
    print("\n🎨 STEP 5: Visualization")
    print("-" * 40)
    
    # Load original data for visualization
    data = pd.read_csv(file_path)
    
    # Create comprehensive visualization report
    create_comprehensive_visualization_report(
        data=data,
        model=model,
        y_true=y_test,
        y_pred=y_pred,
        train_metrics=training_history['train_metrics'],
        test_metrics=evaluation_results['metrics'],
        save_dir='../results/'
    )
    
    # Step 6: Generate Report
    print("\n📋 STEP 6: Generate Final Report")
    print("-" * 40)
    
    generate_final_report(data, model, training_history, evaluation_results)
    
    print("\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"📅 Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


def generate_final_report(data, model, training_history, evaluation_results):
    """
    Generate a comprehensive final report of the project.
    
    Args:
        data (pandas.DataFrame): Original dataset
        model: Trained model
        training_history (dict): Training results
        evaluation_results (dict): Evaluation results
    """
    print("📊 GENERATING FINAL REPORT")
    print("-" * 40)
    
    # Model summary
    summary = model.get_model_summary()
    
    print(f"🏠 Model Summary:")
    print(f"   • Model Type: {summary['model_type']}")
    print(f"   • Features: {summary['feature_count']}")
    print(f"   • Intercept: ${summary['intercept']:,.2f}")
    
    print(f"\n📈 Performance Metrics:")
    print(f"   • Training R²: {training_history['train_metrics']['R²']:.4f}")
    print(f"   • Testing R²: {evaluation_results['metrics']['R²']:.4f}")
    print(f"   • Training MAE: ${training_history['train_metrics']['MAE']:,.0f}")
    print(f"   • Testing MAE: ${evaluation_results['metrics']['MAE']:,.0f}")
    
    print(f"\n🎯 Feature Importance:")
    importance_df = model.get_feature_importance()
    for _, row in importance_df.head(5).iterrows():
        print(f"   • {row['feature']}: ${row['coefficient']:,.2f}")
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   • Total houses: {len(data)}")
    print(f"   • Price range: ${data['price'].min():,.0f} - ${data['price'].max():,.0f}")
    print(f"   • Average price: ${data['price'].mean():,.0f}")
    print(f"   • Square footage range: {data['square_footage'].min()} - {data['square_footage'].max()} sq ft")
    
    print(f"\n💡 Key Insights:")
    print(f"   • Model explains {evaluation_results['metrics']['R²']*100:.1f}% of price variance")
    print(f"   • Average prediction error: ${evaluation_results['metrics']['MAE']:,.0f}")
    print(f"   • Most important feature: {importance_df.iloc[0]['feature']}")
    
    print(f"\n📁 Output Files:")
    print(f"   • Model: ../results/house_price_model.joblib")
    print(f"   • Visualizations: ../results/*.png")
    print(f"   • Notebook: ../notebooks/house_price_prediction.ipynb")


def run_quick_test():
    """
    Run a quick test to verify the pipeline works.
    """
    print("🧪 Running quick test...")
    
    try:
        # Test data loading
        data = pd.read_csv("data/house_data.csv")
        print(f"✅ Data loading: {data.shape}")
        
        # Test preprocessing
        X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_pipeline("data/house_data.csv")
        print(f"✅ Preprocessing: {X_train.shape}, {X_test.shape}")
        
        # Test model training
        model, training_history, evaluation_results = create_and_train_model(
            X_train, X_test, y_train, y_test, perform_cross_validation=False
        )
        print(f"✅ Model training: R² = {evaluation_results['metrics']['R²']:.4f}")
        
        print("✅ All tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False


if __name__ == "__main__":
    # Check if running in test mode
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_quick_test()
    else:
        main() 