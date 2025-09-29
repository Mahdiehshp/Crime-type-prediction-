import pandas as pd
import numpy as np
from hdbscan import HDBSCAN
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, IsolationForest
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from imblearn.over_sampling import BorderlineSMOTE
import holidays
import matplotlib.pyplot as plt
import seaborn as sns
import folium

# Load and prepare dataset
data = pd.read_csv('Crime.csv', low_memory=False)
features = ['Latitude', 'Longitude', 'Street Type', 'Dispatch Date / Time']
target = 'Crime Name1'
data = data[features + [target]].copy().dropna()

# Remove records with zero values in Latitude or Longitude
data = data[(data['Latitude'] != 0) & (data['Longitude'] != 0)]

# Extract time features
data['Dispatch Date / Time'] = pd.to_datetime(data['Dispatch Date / Time'], format='%m/%d/%Y %I:%M:%S %p')
data['hour'] = data['Dispatch Date / Time'].dt.hour
data['day_of_week'] = data['Dispatch Date / Time'].dt.dayofweek
data['month'] = data['Dispatch Date / Time'].dt.month
data['year'] = data['Dispatch Date / Time'].dt.year
data['date'] = data['Dispatch Date / Time'].dt.date

# Yearly patterns (crimes by year)
data['year'] = data['Dispatch Date / Time'].dt.year
yearly_crime_counts = data.groupby('year').size()

# Create Line Chart for yearly crime counts
plt.figure(figsize=(10, 6))
yearly_crime_counts.plot(kind='line', marker='o')
plt.title('Crime Distribution by year')
plt.xlabel('year')
plt.ylabel('Number of Crimes')
plt.grid(True)
plt.savefig('yearly_crime_line.png')
plt.close()

# Deleting data for 2025 due to changes in federal law
data = data[data['Dispatch Date / Time'] <= '2024-12-31']

# Define US holidays using the holidays library
us_holidays = holidays.US()
data['is_holiday'] = data['date'].apply(lambda x: 1 if x in us_holidays else 0)

# Additional feature engineering to improve distinction between classes
data['is_weekend'] = data['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
data['lat_long_interaction'] = data['Latitude'] * data['Longitude']

# Define features
cluster_features = ['Latitude', 'Longitude']
predict_features = ['Latitude', 'Longitude', 'Street Type', 'hour', 'day_of_week', 'month', 'is_holiday', 'is_weekend', 'lat_long_interaction']
categorical_features = ['Street Type']
numeric_features = ['Latitude', 'Longitude', 'hour', 'day_of_week', 'month', 'is_holiday', 'is_weekend', 'lat_long_interaction']

# Remove outliers using IsolationForest to reduce noise, especially in minority classes
iso = IsolationForest(contamination=0.05, random_state=42)
data['outlier'] = iso.fit_predict(data[cluster_features])
data = data[data['outlier'] == 1].drop(columns=['outlier'])

# Clustering with HDBSCAN
hdbscan = HDBSCAN(min_cluster_size=10, min_samples=5, metric='euclidean')
data['cluster'] = hdbscan.fit_predict(data[cluster_features])

# Prepare features for prediction
X = data[predict_features]
y = data[target]
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Preprocess data
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
    ])
X_processed = preprocessor.fit_transform(X)

# Handle imbalanced data with BorderlineSMOTE
smote = BorderlineSMOTE(random_state=42)
X_processed_res, y_encoded_res = smote.fit_resample(X_processed, y_encoded)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_processed_res, y_encoded_res, test_size=0.2, random_state=42)

# Define models with initial setups
models = {
    'RandomForest': RandomForestClassifier(random_state=42),
    'GradientBoosting': GradientBoostingClassifier(random_state=42),
    'XGBoost': XGBClassifier(random_state=42)
}

# Hyperparameter tuning with GridSearchCV using StratifiedKFold
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# Tune RandomForest
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20],
    'min_samples_split': [5, 10],
    'min_samples_leaf': [2, 4],
    'max_features': ['sqrt']
}
grid_rf = GridSearchCV(models['RandomForest'], param_grid_rf, cv=cv, scoring='f1_weighted', n_jobs=-1)
grid_rf.fit(X_train, y_train)
models['RandomForest'] = grid_rf.best_estimator_
print(f'Best params for RandomForest: {grid_rf.best_params_}')

# Tune XGBoost
param_grid_xgb = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8],
    'colsample_bytree': [0.8],
    'reg_alpha': [0.1, 1],
    'reg_lambda': [1, 10]
}
grid_xgb = GridSearchCV(models['XGBoost'], param_grid_xgb, cv=cv, scoring='f1_weighted', n_jobs=-1)
grid_xgb.fit(X_train, y_train)
models['XGBoost'] = grid_xgb.best_estimator_
print(f'Best params for XGBoost: {grid_xgb.best_params_}')

# Tune GradientBoosting
param_grid_gb = {
    'n_estimators': [100],
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8]
}
grid_gb = GridSearchCV(models['GradientBoosting'], param_grid_gb, cv=cv, scoring='f1_weighted', n_jobs=-1)
grid_gb.fit(X_train, y_train)
models['GradientBoosting'] = grid_gb.best_estimator_
print(f'Best params for GradientBoosting: {grid_gb.best_params_}')

# Define VotingClassifier with tuned models
models['VotingClassifier'] = VotingClassifier(
    estimators=[
        ('rf', models['RandomForest']),
        ('gb', models['GradientBoosting']),
        ('xgb', models['XGBoost'])
    ], 
    voting='soft'
)

# Cross-validation evaluation for all models
cv_full = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    scores_acc = cross_val_score(model, X_processed_res, y_encoded_res, cv=cv_full, scoring='accuracy', n_jobs=-1)
    scores_f1 = cross_val_score(model, X_processed_res, y_encoded_res, cv=cv_full, scoring='f1_weighted', n_jobs=-1)
    print(f'{name} - CV Accuracy: {scores_acc.mean():.2f} (±{scores_acc.std():.2f}), CV F1-Score: {scores_f1.mean():.2f} (±{scores_f1.std():.2f})')

# Train and evaluate on train and test sets
for name, model in models.items():
    model.fit(X_train, y_train)
    
    # Predictions on train set
    y_train_pred = model.predict(X_train)
    y_train_pred_decoded = label_encoder.inverse_transform(y_train_pred)
    y_train_decoded = label_encoder.inverse_transform(y_train)
    train_accuracy = accuracy_score(y_train_decoded, y_train_pred_decoded)
    train_f1 = f1_score(y_train_decoded, y_train_pred_decoded, average='weighted')
    print(f'{name} - Train Accuracy: {train_accuracy:.2f}, Train F1-Score: {train_f1:.2f}')
    
    # Per-class metrics for train
    train_report = classification_report(y_train_decoded, y_train_pred_decoded)
    print(f'{name} Train Classification Report:\n{train_report}')
    
    # Predictions on test set
    y_test_pred = model.predict(X_test)
    y_test_pred_decoded = label_encoder.inverse_transform(y_test_pred)
    y_test_decoded = label_encoder.inverse_transform(y_test)
    test_accuracy = accuracy_score(y_test_decoded, y_test_pred_decoded)
    test_f1 = f1_score(y_test_decoded, y_test_pred_decoded, average='weighted')
    print(f'{name} - Test Accuracy: {test_accuracy:.2f}, Test F1-Score: {test_f1:.2f}')
    
    # Per-class metrics for test
    test_report = classification_report(y_test_decoded, y_test_pred_decoded)
    print(f'{name} Test Classification Report:\n{test_report}')
    
    # Confusion Matrix for test set (save for RandomForest)
    if name == 'RandomForest':
        cm = confusion_matrix(y_test_decoded, y_test_pred_decoded)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix - {name} (Test)')
        plt.savefig(f'confusion_matrix_{name}_test.png')
        plt.close()

# Learning Curve for RandomForest
train_sizes, train_scores, val_scores = learning_curve(models['RandomForest'], X_processed_res, y_encoded_res, cv=5, scoring='f1_weighted', n_jobs=-1)
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_scores.mean(axis=1), label='Training Score')
plt.plot(train_sizes, val_scores.mean(axis=1), label='Validation Score')
plt.title('Learning Curve for RandomForest')
plt.xlabel('Training Size')
plt.ylabel('F1-Score')
plt.legend()
plt.grid(True)
plt.savefig('learning_curve_rf.png')
plt.close()

from sklearn.metrics import roc_auc_score

# Calculate AUC for each model on test set
for name, model in models.items():
    y_proba = model.predict_proba(X_test)
    auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
    print(f'{name} - Test AUC: {auc:.2f}')


#########################################################################
#########################################################################
#########################################################################
#########################################################################
#########################################################################
#########################################################################

