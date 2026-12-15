"""
PROJECT 01: CUSTOMER ANALYTICS
Script 01 - Dataset Exploration

Purpose:
    Understand the structure of the BankChurners dataset: dimensions,
    column names, data types, missing values, duplicates and an initial
    statistical summary.

Run from the project root:
    python analysis/01_dataset_exploration.py
"""

import pandas as pd


# %% LOAD DATA

DATA_PATH = "data/BankChurners.csv"

df = pd.read_csv(DATA_PATH)


# %% 1. FIRST FIVE RECORDS

print("\nFIRST FIVE RECORDS")
print(df.head())


# %% 2. DATASET DIMENSIONS

print("\nDATASET DIMENSIONS")
print(df.shape)


# %% 3. COLUMN NAMES

print("\nCOLUMN NAMES")
print(df.columns.tolist())


# %% 4. DATA TYPES AND MISSING VALUES

print("\nDATASET INFORMATION")
df.info()


# %% 5. STATISTICAL SUMMARY

print("\nSTATISTICAL SUMMARY")
print(df.describe())


# %% 6. MISSING VALUES

print("\nMISSING VALUES")
print(df.isnull().sum())


# %% 7. DUPLICATE RECORDS

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())