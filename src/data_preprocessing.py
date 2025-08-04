"""
Data Preprocessing Module for House Price Prediction
PRODIGY ML Track - Task 01

This module contains functions for data cleaning, feature engineering,
and data splitting for the house price prediction project.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def load_data(file_path):
    """
    Load house data from CSV file.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pandas.DataFrame: Loaded dataset
    """
    try:
        data = pd.read_csv(file_path)
        print(f"✅ Data loaded successfully: {data.shape[0]} rows, {data.shape[1]} columns")
        return data
    except FileNotFoundError:
        print(f"❌ Error: File {file_path} not found")
        return None
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None


def check_data_quality(data):
    """
    Perform comprehensive data quality checks.
    
    Args:
        data (pandas.DataFrame): Input dataset
        
    Returns:
        dict: Dictionary containing data quality metrics
    """
    quality_report = {
        'total_rows': len(data),
        'total_columns': len(data.columns),
        'missing_values': data.isnull().sum().to_dict(),
        'duplicate_rows': data.duplicated().sum(),
        'data_types': data.dtypes.to_dict(),
        'numeric_columns': data.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': data.select_dtypes(include=['object']).columns.tolist()
    }
    
    print("📊 Data Quality Report:")
    print(f"   • Total rows: {quality_report['total_rows']}")
    print(f"   • Total columns: {quality_report['total_columns']}")
    print(f"   • Duplicate rows: {quality_report['duplicate_rows']}")
    print(f"   • Missing values: {sum(quality_report['missing_values'].values())}")
    
    return quality_report


def clean_data(data):
    """
    Clean the dataset by handling missing values, outliers, and data type issues.
    
    Args:
        data (pandas.DataFrame): Input dataset
        
    Returns:
        pandas.DataFrame: Cleaned dataset
    """
    # Create a copy to avoid modifying original data
    cleaned_data = data.copy()
    
    # Remove duplicates
    initial_rows = len(cleaned_data)
    cleaned_data = cleaned_data.drop_duplicates()
    removed_duplicates = initial_rows - len(cleaned_data)
    
    # Handle missing values
    for column in cleaned_data.columns:
        if cleaned_data[column].isnull().sum() > 0:
            if cleaned_data[column].dtype in ['int64', 'float64']:
                # For numeric columns, fill with median
                cleaned_data[column].fillna(cleaned_data[column].median(), inplace=True)
            else:
                # For categorical columns, fill with mode
                cleaned_data[column].fillna(cleaned_data[column].mode()[0], inplace=True)
    
    # Remove outliers using IQR method for numeric columns
    numeric_columns = cleaned_data.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        Q1 = cleaned_data[column].quantile(0.25)
        Q3 = cleaned_data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Remove outliers
        cleaned_data = cleaned_data[
            (cleaned_data[column] >= lower_bound) & 
            (cleaned_data[column] <= upper_bound)
        ]
    
    print(f"🧹 Data cleaning completed:")
    print(f"   • Removed {removed_duplicates} duplicate rows")
    print(f"   • Removed outliers from numeric columns")
    print(f"   • Final dataset: {len(cleaned_data)} rows")
    
    return cleaned_data


def engineer_features(data):
    """
    Create new features to improve model performance.
    
    Args:
        data (pandas.DataFrame): Input dataset
        
    Returns:
        pandas.DataFrame: Dataset with engineered features
    """
    # Create a copy to avoid modifying original data
    engineered_data = data.copy()
    
    # Feature 1: Price per square foot
    engineered_data['price_per_sqft'] = engineered_data['price'] / engineered_data['square_footage']
    
    # Feature 2: Total rooms (bedrooms + bathrooms)
    engineered_data['total_rooms'] = engineered_data['bedrooms'] + engineered_data['bathrooms']
    
    # Feature 3: Bedroom to bathroom ratio
    engineered_data['bedroom_bathroom_ratio'] = engineered_data['bedrooms'] / engineered_data['bathrooms']
    
    # Feature 4: Square footage per bedroom
    engineered_data['sqft_per_bedroom'] = engineered_data['square_footage'] / engineered_data['bedrooms']
    
    # Feature 5: Square footage per bathroom
    engineered_data['sqft_per_bathroom'] = engineered_data['square_footage'] / engineered_data['bathrooms']
    
    # Feature 6: House size category (small, medium, large)
    engineered_data['size_category'] = pd.cut(
        engineered_data['square_footage'],
        bins=[0, 1500, 2500, float('inf')],
        labels=['small', 'medium', 'large']
    )
    
    # Convert categorical to numeric
    engineered_data['size_category_numeric'] = engineered_data['size_category'].cat.codes
    
    print("🔧 Feature engineering completed:")
    print(f"   • Added 6 new features")
    print(f"   • Features: price_per_sqft, total_rooms, bedroom_bathroom_ratio,")
    print(f"     sqft_per_bedroom, sqft_per_bathroom, size_category")
    
    return engineered_data


def prepare_features(data, target_column='price'):
    """
    Prepare features and target for modeling.
    
    Args:
        data (pandas.DataFrame): Input dataset
        target_column (str): Name of the target column
        
    Returns:
        tuple: (X, y) where X is features and y is target
    """
    # Select features (exclude target and non-numeric columns)
    feature_columns = [col for col in data.columns 
                      if col != target_column and data[col].dtype in ['int64', 'float64']]
    
    X = data[feature_columns]
    y = data[target_column]
    
    print(f"🎯 Feature preparation completed:")
    print(f"   • Features: {len(feature_columns)}")
    print(f"   • Target: {target_column}")
    print(f"   • Feature columns: {feature_columns}")
    
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Args:
        X (pandas.DataFrame): Feature matrix
        y (pandas.Series): Target variable
        test_size (float): Proportion of data for testing
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )
    
    print(f"✂️ Data splitting completed:")
    print(f"   • Training set: {len(X_train)} samples ({1-test_size:.0%})")
    print(f"   • Testing set: {len(X_test)} samples ({test_size:.0%})")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler.
    
    Args:
        X_train (pandas.DataFrame): Training features
        X_test (pandas.DataFrame): Testing features
        
    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    
    # Fit scaler on training data and transform both sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame with original column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    print("📏 Feature scaling completed:")
    print(f"   • Applied StandardScaler to {len(X_train.columns)} features")
    
    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(file_path, target_column='price'):
    """
    Complete preprocessing pipeline from data loading to scaled features.
    
    Args:
        file_path (str): Path to the CSV file
        target_column (str): Name of the target column
        
    Returns:
        tuple: (X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names)
    """
    print("🚀 Starting preprocessing pipeline...")
    print("=" * 50)
    
    # Step 1: Load data
    data = load_data(file_path)
    if data is None:
        return None, None, None, None, None, None
    
    # Step 2: Check data quality
    quality_report = check_data_quality(data)
    
    # Step 3: Clean data
    cleaned_data = clean_data(data)
    
    # Step 4: Engineer features
    engineered_data = engineer_features(cleaned_data)
    
    # Step 5: Prepare features and target
    X, y = prepare_features(engineered_data, target_column)
    
    # Step 6: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Step 7: Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    print("=" * 50)
    print("✅ Preprocessing pipeline completed successfully!")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()


if __name__ == "__main__":
    # Test the preprocessing pipeline
    file_path = "data/house_data.csv"
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_pipeline(file_path)
    
    if X_train is not None:
        print(f"\n📋 Final dataset summary:")
        print(f"   • Training features shape: {X_train.shape}")
        print(f"   • Testing features shape: {X_test.shape}")
        print(f"   • Training target shape: {y_train.shape}")
        print(f"   • Testing target shape: {y_test.shape}")
        print(f"   • Feature names: {feature_names}") 