# Crime Type Prediction using Machine Learning

A comprehensive machine learning project that predicts crime types based on spatiotemporal and location features using crime data from Montgomery County, MD.

## Overview

This project implements multiple machine learning classification algorithms to predict crime types by analyzing patterns in location, time, and street data. The models are trained on publicly available crime data to provide insights for public safety analysis.

**Data Source:** [Montgomery County, MD Open Data Portal - Crime Dataset](https://data.montgomerycountymd.gov/dataset/crime)

## Features

- **Spatiotemporal Analysis**: Extracts meaningful features from location coordinates, time, date, and street information
- **Advanced Feature Engineering**:
  - Holiday detection using US federal holidays
  - Weekend vs weekday patterns
  - Hour, day, month, and year extraction
  - Latitude-longitude interaction features
- **Data Quality**: Outlier removal using Isolation Forest
- **Geographic Clustering**: HDBSCAN clustering for location-based patterns
- **Class Imbalance Handling**: BorderlineSMOTE for balanced training
- **Hyperparameter Optimization**: GridSearchCV with stratified cross-validation

## Models Implemented

1. **Random Forest Classifier** - Ensemble learning with decision trees
2. **Gradient Boosting Classifier** - Sequential boosting algorithm
3. **XGBoost Classifier** - Optimized gradient boosting
4. **Voting Classifier** - Soft voting ensemble combining all three models

## Requirements
- pandas  
- numpy  
- scikit-learn  
- xgboost  
- imbalanced-learn  
- hdbscan  
- holidays  
- matplotlib  
- seaborn  
- folium  

### Install dependencies:
```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn hdbscan holidays matplotlib seaborn folium
```

## Dataset

The project uses the `Crime.csv` dataset with the following key features:

- **Latitude** and **Longitude**: Geographic coordinates
- **Street Type**: Type of street where crime occurred
- **Dispatch Date / Time**: Timestamp of crime report
- **Crime Name1**: Target variable (crime type)

**Note**: Data from 2025 is excluded due to changes in federal law.

## Usage

1. Download the crime dataset from [Montgomery County Open Data Portal](https://data.montgomerycountymd.gov/dataset/crime)
2. Save it as `Crime.csv` in the project directory
3. Run the prediction script:
```bash
python Crimepredict.py
```

## Model Performance

The script evaluates models using:

- **Accuracy Score**
- **F1-Score (Weighted)**
- **Cross-Validation** (5-fold Stratified)
- **AUC-ROC** (One-vs-Rest, Weighted)
- **Classification Report** (per-class metrics)
- **Confusion Matrix**

## Visualizations

The script generates several visualizations:

- `yearly_crime_line.png` - Crime distribution trends by year
- `confusion_matrix_RandomForest_test.png` - Confusion matrix for test set
- `learning_curve_rf.png` - Learning curve showing model performance vs training size

## Key Techniques

- **Outlier Detection**: Isolation Forest removes 5% of noisy data points
- **Clustering**: HDBSCAN identifies geographic crime hotspots
- **Feature Preprocessing**: StandardScaler for numeric features, OneHotEncoder for categorical
- **Cross-Validation**: Stratified K-Fold ensures balanced class distribution
- **Ensemble Learning**: Voting Classifier combines predictions from multiple models

## Results

Each model is evaluated on both training and test sets with detailed metrics:

- Cross-validation scores with standard deviation
- Train/test accuracy and F1-scores
- Per-class precision, recall, and F1-score
- AUC-ROC scores for multi-class classification

## Future Improvements

- Add more geographic features (distance to landmarks, population density)
- Implement deep learning models (LSTM, CNN)
- Real-time prediction API
- Interactive dashboard with crime heatmaps
- Time series forecasting for crime trends

## License

This project uses public domain data from Montgomery County, MD.





