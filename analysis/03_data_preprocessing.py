"""
PROJECT 01: CUSTOMER ANALYTICS
Script 03 - Data Preprocessing

Purpose:
    Data cleaning and feature preparation (Session 4) followed by the
    preparation of segmentation features (Session 5): feature selection,
    categorical/numerical inspection, outlier investigation, one-hot
    encoding and standardization.

Outputs (saved for the next scripts):
    data/processed/segmentation_clean.csv   - cleaned working dataset
                                              (keeps Attrition_Flag for
                                              evaluating clusters later)
    data/processed/X_scaled.csv             - standardized feature matrix

Run from the project root:
    python analysis/03_data_preprocessing.py
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


# %% LOAD DATA

DATA_PATH = "data/BankChurners.csv"
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)


# =============================================================================
# SESSION 4: DATA CLEANING AND FEATURE PREPARATION
# =============================================================================

# %% 1. IDENTIFY COLUMNS TO EXCLUDE FROM SEGMENTATION

columns_to_drop = [
    "CLIENTNUM",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2"
]

# Keep the original dataset unchanged
segmentation_df = df.drop(columns=columns_to_drop)

print("\nDATASET AFTER REMOVING UNNECESSARY COLUMNS")
print(segmentation_df.shape)

print("\nREMAINING COLUMNS")
print(segmentation_df.columns.tolist())


# %% 2. IDENTIFY CATEGORICAL VARIABLES

categorical_columns = segmentation_df.select_dtypes(
    include=["object", "str"]
).columns

print("\nCATEGORICAL COLUMNS")
print(categorical_columns.tolist())

print("\nUNIQUE VALUES IN EACH CATEGORICAL COLUMN")

for column in categorical_columns:
    print(f"\n{column}")
    print(segmentation_df[column].value_counts())


# %% 3. EXAMINE NUMERICAL VARIABLES

numerical_columns = segmentation_df.select_dtypes(
    include=["number"]
).columns

print("\nNUMERICAL COLUMNS")
print(numerical_columns.tolist())

print("\nNUMERICAL SUMMARY")
print(segmentation_df[numerical_columns].describe())

print("\nCHECK FOR NEGATIVE VALUES")
print((segmentation_df[numerical_columns] < 0).sum())


# %% 4. OUTLIER DETECTION USING IQR

print("\nOUTLIER ANALYSIS")

for column in numerical_columns:

    Q1 = segmentation_df[column].quantile(0.25)
    Q3 = segmentation_df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = segmentation_df[
        (segmentation_df[column] < lower_bound) |
        (segmentation_df[column] > upper_bound)
    ]

    print(f"\n{column}")
    print("Potential outliers:", len(outliers))


# =============================================================================
# SESSION 5: PREPARE SEGMENTATION FEATURES
# =============================================================================

# %% REMOVE CUSTOMER STATUS FROM CLUSTERING FEATURES
# We will use it later to evaluate the clusters.

X = segmentation_df.drop(columns=["Attrition_Flag"])

print("\nSEGMENTATION FEATURE DATASET")
print(X.shape)

print("\nDATA TYPES")
print(X.dtypes)

print("\nCHECK CATEGORICAL VARIABLES")
print(X.select_dtypes(include=["object", "str"]).head())


# %% ONE-HOT ENCODING

# Identify categorical and numerical columns
categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Convert categorical variables into numerical columns
X_encoded = pd.get_dummies(
    X,
    columns=categorical_features,
    dtype=int
)

print("\nORIGINAL FEATURE SHAPE")
print(X.shape)

print("\nENCODED FEATURE SHAPE")
print(X_encoded.shape)

print("\nENCODED DATA PREVIEW")
print(X_encoded.head())

print("\nCHECK DATA TYPES")
print(X_encoded.dtypes.value_counts())


# %% FEATURE STANDARDIZATION

# Create the scaler
scaler = StandardScaler()

# Standardize all encoded features
X_scaled = scaler.fit_transform(X_encoded)

# Convert back to DataFrame for easier inspection
X_scaled = pd.DataFrame(
    X_scaled,
    columns=X_encoded.columns
)

print("\nSCALED DATASET SHAPE")
print(X_scaled.shape)

print("\nSCALED DATA PREVIEW")
print(X_scaled.head())

print("\nCHECK FEATURE MEANS")
print(X_scaled.mean().round(2).head(10))

print("\nCHECK FEATURE STANDARD DEVIATIONS")
print(X_scaled.std().round(2).head(10))


# %% SAVE OUTPUTS FOR SCRIPTS 04 AND 05

segmentation_df.to_csv(PROCESSED_DIR / "segmentation_clean.csv", index=False)
X_scaled.to_csv(PROCESSED_DIR / "X_scaled.csv", index=False)

print("\nSAVED PROCESSED FILES")
print(PROCESSED_DIR / "segmentation_clean.csv")
print(PROCESSED_DIR / "X_scaled.csv")