# WEEK 4 - MAJOR PROJECT
# HEART DISEASE PREDICTION USING MACHINE LEARNING

# STEP 1: Import Required Libraries

import pandas as pd
import os

# Set project folder paths

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# STEP 2: Load the Dataset

file_path = os.path.join(
    os.path.dirname(__file__),
    "dataset",
    "heart_disease_uci.csv"
)

data = pd.read_csv(file_path)


# STEP 3: Display First Five Rows

print("FIRST FIVE ROWS:")
print(data.head())


# STEP 4: Display Dataset Shape

print("\nDATASET SHAPE:")
print(data.shape)

print("\nTOTAL ROWS:", data.shape[0])
print("TOTAL COLUMNS:", data.shape[1])


# STEP 5: Display Column Names

print("\nCOLUMN NAMES:")
print(data.columns.tolist())


# STEP 6: Display Dataset Information

print("\nDATASET INFORMATION:")
data.info()


# STEP 7: Display Statistical Summary

print("\nSTATISTICAL SUMMARY:")
print(data.describe())


# STEP 8: Check Missing Values

print("\nMISSING VALUES:")
print(data.isnull().sum())


# STEP 9: Check Duplicate Records

print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())


# STEP 10: Check Target Column

print("\nTARGET COLUMN VALUE COUNTS:")

if "target" in data.columns:
    print(data["target"].value_counts())

elif "num" in data.columns:
    print(data["num"].value_counts())

else:
    print("Target column not identified. We will inspect the dataset.")


print("\nDATASET LOADED AND ANALYZED SUCCESSFULLY!")

# STEP 2: DATA CLEANING AND EDA


import matplotlib.pyplot as plt
import seaborn as sns


# STEP 2.1: Remove Unnecessary Columns

data = data.drop(columns=["id", "dataset"])

print("\nUNNECESSARY COLUMNS REMOVED!")


# STEP 2.2: Convert Target into Binary Classification

data["target"] = (data["num"] > 0).astype(int)

# Remove original target column

data = data.drop(columns=["num"])

print("\nBINARY TARGET CREATED!")

print(data["target"].value_counts())

print("\nTARGET MEANING:")
print("0 = No Heart Disease")
print("1 = Heart Disease Present")


# STEP 2.3: Check Missing Values Again

print("\nMISSING VALUES AFTER INITIAL CLEANING:")
print(data.isnull().sum())


# STEP 2.4: Visualize Heart Disease Distribution

plt.figure(figsize=(7, 5))

sns.countplot(
    data=data,
    x="target"
)

plt.title("Heart Disease Distribution")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")

plt.savefig(
    os.path.join(OUTPUT_DIR, "heart_disease_distribution.png")
)


plt.show()


# STEP 2.5: Visualize Age Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    data=data,
    x="age",
    hue="target",
    bins=20,
    kde=True
)

plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.ylabel("Number of Patients")

plt.savefig(
    os.path.join(OUTPUT_DIR, "age_distribution.png")
)

plt.show()


# STEP 2.6: Generate Correlation Heatmap

numeric_data = data.select_dtypes(include="number")

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Heart Disease Dataset Correlation Heatmap")

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
)

plt.show()


# STEP 2.7: Save Prepared Dataset

data.to_csv(
    os.path.join(DATASET_DIR, "heart_disease_cleaned.csv"),
    index=False
)

print("\nPREPARED DATASET SAVED SUCCESSFULLY!")

print("\nDATA CLEANING AND EDA COMPLETED!")

# ==========================================
# STEP 3: DATA PREPROCESSING
# ==========================================

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import joblib


print("\n===================================")
print("STEP 3: DATA PREPROCESSING")
print("===================================")

# Separate input features and target
X = data.drop(columns=["target"])
y = data["target"]

print("\nINPUT DATA SHAPE:", X.shape)
print("TARGET DATA SHAPE:", y.shape)

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNUMERICAL FEATURES:")
print(numeric_features)

print("\nCATEGORICAL FEATURES:")
print(categorical_features)

# Handle missing values and scale numerical data
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# Handle missing values and encode categorical data
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

print("\nDATA PREPROCESSING PIPELINE CREATED!")


# ==========================================
# STEP 4: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA SHAPE:", X_train.shape)
print("TESTING DATA SHAPE:", X_test.shape)

print("\nDATASET SPLIT COMPLETED!")


# ==========================================
# STEP 5: TRAIN LOGISTIC REGRESSION
# ==========================================

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ))
    ]
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

logistic_accuracy = accuracy_score(
    y_test,
    logistic_predictions
)

print("\nLOGISTIC REGRESSION TRAINED SUCCESSFULLY!")

print("\nLOGISTIC REGRESSION ACCURACY:")
print(logistic_accuracy)

print("\nLOGISTIC REGRESSION CLASSIFICATION REPORT:")
print(classification_report(y_test, logistic_predictions))


# ==========================================
# STEP 6: TRAIN RANDOM FOREST
# ==========================================

random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ]
)

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("\nRANDOM FOREST TRAINED SUCCESSFULLY!")

print("\nRANDOM FOREST ACCURACY:")
print(rf_accuracy)

print("\nRANDOM FOREST CLASSIFICATION REPORT:")
print(classification_report(y_test, rf_predictions))


# ==========================================
# STEP 7: COMPARE MODELS
# ==========================================

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": [
        logistic_accuracy,
        rf_accuracy
    ]
})

print("\nMODEL COMPARISON:")
print(comparison)

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison.csv"),
    index=False
)


# ==========================================
# STEP 8: CONFUSION MATRIX
# ==========================================

best_model = (
    logistic_model
    if logistic_accuracy >= rf_accuracy
    else random_forest_model
)

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Disease", "Heart Disease"]
)

display.plot(cmap="Blues")

plt.title("Heart Disease Prediction - Confusion Matrix")

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png")
)

plt.show()


# STEP 9: SAVE BEST MODEL


joblib.dump(
    best_model,
    os.path.join(OUTPUT_DIR, "heart_disease_model.pkl")
)

print("\nBEST MODEL SAVED SUCCESSFULLY!")

print("\nMODEL COMPARISON SAVED SUCCESSFULLY!")

print("\nWEEK 4 MODEL TRAINING COMPLETED!")