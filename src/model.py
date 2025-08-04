"""
Linear Regression Model for House Price Prediction
PRODIGY ML Track - Task 01

This module contains the linear regression model implementation,
training, evaluation, and model persistence functions.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import warnings
warnings.filterwarnings('ignore')


class HousePricePredictor:
    """
    A comprehensive linear regression model for house price prediction.
    
    This class encapsulates the entire modeling pipeline including
    training, evaluation, prediction, and model persistence.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the HousePricePredictor.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.training_history = {}
        
    def train(self, X_train, y_train, X_test=None, y_test=None, 
              perform_cross_validation=True, perform_grid_search=False):
        """
        Train the linear regression model.
        
        Args:
            X_train (pandas.DataFrame): Training features
            y_train (pandas.Series): Training target
            X_test (pandas.DataFrame): Testing features (optional)
            y_test (pandas.Series): Testing target (optional)
            perform_cross_validation (bool): Whether to perform cross-validation
            perform_grid_search (bool): Whether to perform hyperparameter tuning
            
        Returns:
            dict: Training results and metrics
        """
        print("🏠 Training House Price Prediction Model...")
        print("=" * 50)
        
        # Store feature names
        self.feature_names = X_train.columns.tolist()
        
        # Initialize the model
        self.model = LinearRegression()
        
        # Perform cross-validation if requested
        if perform_cross_validation:
            cv_scores = cross_val_score(
                self.model, X_train, y_train, 
                cv=5, scoring='r2', n_jobs=-1
            )
            print(f"📊 Cross-validation R² scores: {cv_scores}")
            print(f"   • Mean CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Perform grid search if requested
        if perform_grid_search:
            print("🔍 Performing hyperparameter tuning...")
            param_grid = {
                'fit_intercept': [True, False],
                'positive': [True, False]
            }
            
            grid_search = GridSearchCV(
                self.model, param_grid, cv=5, scoring='r2', n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            
            self.model = grid_search.best_estimator_
            print(f"   • Best parameters: {grid_search.best_params_}")
            print(f"   • Best CV score: {grid_search.best_score_:.4f}")
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(X_train)
        
        # Calculate training metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred, "Training")
        
        # Calculate test metrics if test data is provided
        test_metrics = {}
        if X_test is not None and y_test is not None:
            y_test_pred = self.model.predict(X_test)
            test_metrics = self._calculate_metrics(y_test, y_test_pred, "Testing")
        
        # Store training history
        self.training_history = {
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'feature_names': self.feature_names,
            'model_coefficients': dict(zip(self.feature_names, self.model.coef_)),
            'intercept': self.model.intercept_
        }
        
        print("=" * 50)
        print("✅ Model training completed!")
        
        return self.training_history
    
    def _calculate_metrics(self, y_true, y_pred, dataset_name):
        """
        Calculate comprehensive model evaluation metrics.
        
        Args:
            y_true (pandas.Series): True target values
            y_pred (numpy.ndarray): Predicted target values
            dataset_name (str): Name of the dataset (e.g., "Training", "Testing")
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Calculate percentage errors
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R²': r2,
            'MAPE': mape
        }
        
        print(f"📈 {dataset_name} Metrics:")
        print(f"   • MAE: ${mae:,.0f}")
        print(f"   • RMSE: ${rmse:,.0f}")
        print(f"   • R² Score: {r2:.4f}")
        print(f"   • MAPE: {mape:.2f}%")
        
        return metrics
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Args:
            X (pandas.DataFrame): Features for prediction
            
        Returns:
            numpy.ndarray: Predicted house prices
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")
        
        return self.model.predict(X)
    
    def get_feature_importance(self):
        """
        Get feature importance based on model coefficients.
        
        Returns:
            pandas.DataFrame: Feature importance scores
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': self.model.coef_,
            'absolute_coefficient': np.abs(self.model.coef_)
        })
        
        # Sort by absolute coefficient value
        importance_df = importance_df.sort_values('absolute_coefficient', ascending=False)
        
        return importance_df
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test (pandas.DataFrame): Test features
            y_test (pandas.Series): Test target
            
        Returns:
            dict: Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")
        
        print("🔍 Evaluating model performance...")
        print("=" * 50)
        
        # Make predictions
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, "Test")
        
        # Additional analysis
        residuals = y_test - y_pred
        
        print(f"📊 Residual Analysis:")
        print(f"   • Mean residual: ${residuals.mean():,.0f}")
        print(f"   • Residual std: ${residuals.std():,.0f}")
        print(f"   • Min residual: ${residuals.min():,.0f}")
        print(f"   • Max residual: ${residuals.max():,.0f}")
        
        # Store evaluation results
        self.evaluation_results = {
            'metrics': metrics,
            'predictions': y_pred,
            'residuals': residuals,
            'actual': y_test
        }
        
        return self.evaluation_results
    
    def save_model(self, filepath):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path where to save the model
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'training_history': self.training_history
        }
        
        joblib.dump(model_data, filepath)
        print(f"💾 Model saved to: {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.training_history = model_data['training_history']
        
        print(f"📂 Model loaded from: {filepath}")
    
    def get_model_summary(self):
        """
        Get a comprehensive summary of the trained model.
        
        Returns:
            dict: Model summary including coefficients, metrics, and feature importance
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")
        
        summary = {
            'model_type': 'Linear Regression',
            'intercept': self.model.intercept_,
            'coefficients': dict(zip(self.feature_names, self.model.coef_)),
            'feature_importance': self.get_feature_importance().to_dict('records'),
            'training_metrics': self.training_history.get('train_metrics', {}),
            'test_metrics': self.training_history.get('test_metrics', {}),
            'feature_count': len(self.feature_names)
        }
        
        return summary
    
    def print_model_summary(self):
        """
        Print a formatted model summary.
        """
        summary = self.get_model_summary()
        
        print("📋 Model Summary")
        print("=" * 50)
        print(f"Model Type: {summary['model_type']}")
        print(f"Intercept: ${summary['intercept']:,.2f}")
        print(f"Number of Features: {summary['feature_count']}")
        
        print("\n📊 Feature Coefficients:")
        for feature, coef in summary['coefficients'].items():
            print(f"   • {feature}: ${coef:,.2f}")
        
        if 'test_metrics' in summary and summary['test_metrics']:
            print(f"\n📈 Test Performance:")
            for metric, value in summary['test_metrics'].items():
                if metric in ['MAE', 'RMSE']:
                    print(f"   • {metric}: ${value:,.0f}")
                elif metric == 'R²':
                    print(f"   • {metric}: {value:.4f}")
                else:
                    print(f"   • {metric}: {value:.2f}")


def create_and_train_model(X_train, X_test, y_train, y_test, 
                          perform_cross_validation=True, perform_grid_search=False):
    """
    Convenience function to create and train a house price prediction model.
    
    Args:
        X_train (pandas.DataFrame): Training features
        X_test (pandas.DataFrame): Testing features
        y_train (pandas.Series): Training target
        y_test (pandas.Series): Testing target
        perform_cross_validation (bool): Whether to perform cross-validation
        perform_grid_search (bool): Whether to perform hyperparameter tuning
        
    Returns:
        tuple: (model, training_history, evaluation_results)
    """
    # Create and train the model
    model = HousePricePredictor()
    
    # Train the model
    training_history = model.train(
        X_train, y_train, X_test, y_test,
        perform_cross_validation=perform_cross_validation,
        perform_grid_search=perform_grid_search
    )
    
    # Evaluate the model
    evaluation_results = model.evaluate_model(X_test, y_test)
    
    # Print model summary
    model.print_model_summary()
    
    return model, training_history, evaluation_results


if __name__ == "__main__":
    # Test the model with sample data
    from data_preprocessing import preprocess_pipeline
    
    # Load and preprocess data
    file_path = "data/house_data.csv"
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_pipeline(file_path)
    
    if X_train is not None:
        # Create and train model
        model, training_history, evaluation_results = create_and_train_model(
            X_train, X_test, y_train, y_test
        )
        
        # Save the model
        model.save_model("../results/house_price_model.joblib") 