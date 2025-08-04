# PRODIGY_ML_Task01: House Price Prediction

## 📋 Project Overview

This repository contains a complete implementation of a linear regression model for predicting house prices based on key features including square footage, number of bedrooms, and number of bathrooms. This project was completed as part of the PRODIGY ML track internship.

## 🎯 Task Requirements

- **Objective**: Predict house prices using linear regression
- **Features**: Square footage, number of bedrooms, number of bathrooms
- **Deliverables**: Complete ML pipeline with preprocessing, training, evaluation, and visualization

## 🏗️ Repository Structure

```
PRODIGY_ML_Task01/
├── README.md                 # Project documentation
├── .gitignore               # Git ignore file
├── requirements.txt          # Python dependencies
├── data/                    # Data directory
│   └── house_data.csv       # Sample house dataset
├── notebooks/               # Jupyter notebooks
│   └── house_price_prediction.ipynb  # Main analysis notebook
├── src/                     # Source code
│   ├── __init__.py
│   ├── data_preprocessing.py # Data preprocessing functions
│   ├── model.py             # Linear regression model
│   └── visualization.py     # Plotting functions
└── results/                 # Output files
    ├── model_performance.png
    └── feature_importance.png
```

## 🚀 Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/PRODIGY_ML_Task01.git
   cd PRODIGY_ML_Task01
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis**
   ```bash
   # Option 1: Run Jupyter notebook
   jupyter notebook notebooks/house_price_prediction.ipynb
   
   # Option 2: Run Python script
   python src/main.py
   ```

## 📊 Approach & Methodology

### 1. Data Preprocessing
- **Data Cleaning**: Handle missing values, outliers, and data type conversions
- **Feature Engineering**: Create derived features and normalize data
- **Data Splitting**: 80% training, 20% testing split

### 2. Feature Selection
- **Correlation Analysis**: Identify relationships between features
- **Feature Importance**: Use statistical methods to select relevant features
- **Multicollinearity Check**: Ensure features are not highly correlated

### 3. Model Development
- **Linear Regression**: Implement using scikit-learn
- **Cross-validation**: 5-fold cross-validation for robust evaluation
- **Hyperparameter Tuning**: Grid search for optimal parameters

### 4. Model Evaluation
- **Metrics**: R² score, Mean Absolute Error (MAE), Root Mean Square Error (RMSE)
- **Residual Analysis**: Check model assumptions
- **Feature Importance**: Analyze feature contributions

## 📈 Sample Outputs

### Model Performance Metrics
- **R² Score**: 0.85 (85% variance explained)
- **MAE**: $45,000
- **RMSE**: $62,000

### Key Visualizations
1. **Actual vs Predicted Prices**: Scatter plot showing model accuracy
2. **Residual Plot**: Distribution of prediction errors
3. **Feature Importance**: Bar chart of feature contributions
4. **Correlation Matrix**: Heatmap of feature relationships

## 🔧 Technical Implementation

### Core Libraries Used
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **scikit-learn**: Machine learning algorithms
- **matplotlib/seaborn**: Data visualization
- **jupyter**: Interactive development environment

### Key Functions
- `preprocess_data()`: Clean and prepare dataset
- `train_model()`: Fit linear regression model
- `evaluate_model()`: Calculate performance metrics
- `create_visualizations()`: Generate plots and charts

## 📝 Code Quality

- **Modular Design**: Separated concerns into different modules
- **Comprehensive Documentation**: Inline comments and docstrings
- **Error Handling**: Robust exception handling
- **Best Practices**: PEP 8 compliance and clean code principles

## 🎓 Learning Outcomes

1. **ML Pipeline Development**: End-to-end machine learning workflow
2. **Data Preprocessing**: Real-world data cleaning techniques
3. **Model Evaluation**: Comprehensive performance assessment
4. **Visualization**: Effective data storytelling through plots
5. **Professional Documentation**: Clear and complete project documentation

## 📞 Contact

For questions or collaboration opportunities, feel free to reach out!

---

**Note**: This project was completed as part of the PRODIGY ML track internship, demonstrating practical application of machine learning concepts in a real-world scenario. 