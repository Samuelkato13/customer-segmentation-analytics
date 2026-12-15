"""
PROJECT 01: CUSTOMER ANALYTICS
Script 02 - Exploratory Data Analysis

Purpose:
    Understand customer behaviour (Session 2) and compare customer groups
    by attrition status (Session 3), including bar-chart comparisons.

Run from the project root:
    python analysis/02_exploratory_data_analysis.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# %% LOAD DATA

DATA_PATH = "data/BankChurners.csv"

df = pd.read_csv(DATA_PATH)


# =============================================================================
# SESSION 2: UNDERSTANDING CUSTOMER BEHAVIOUR
# =============================================================================

# %% 1. HOW MANY CUSTOMERS HAVE STAYED OR LEFT?

print("\nCUSTOMER ATTRITION")
print(df["Attrition_Flag"].value_counts())


# %% 2. PERCENTAGE DISTRIBUTION

print("\nATTRITION PERCENTAGES")
print(df["Attrition_Flag"].value_counts(normalize=True) * 100)


# %% 3. AVERAGE CUSTOMER AGE

print("\nAVERAGE CUSTOMER AGE")
print(df["Customer_Age"].mean())


# %% 4. CUSTOMER DISTRIBUTION BY GENDER

print("\nGENDER DISTRIBUTION")
print(df["Gender"].value_counts())


# %% 5. DISTRIBUTION BY CARD CATEGORY

print("\nCARD CATEGORY")
print(df["Card_Category"].value_counts())


# %% 6. AVERAGE TRANSACTION AMOUNT

print("\nAVERAGE TRANSACTION AMOUNT")
print(df["Total_Trans_Amt"].mean())


# %% 7. AVERAGE TRANSACTION COUNT

print("\nAVERAGE TRANSACTION COUNT")
print(df["Total_Trans_Ct"].mean())


# %% 8. CUSTOMER ACTIVITY

print("\nCUSTOMER ACTIVITY")
print(df["Months_Inactive_12_mon"].value_counts().sort_index())


# =============================================================================
# SESSION 3: COMPARING CUSTOMER GROUPS
# =============================================================================

# %% AVERAGE TRANSACTIONS BY CUSTOMER STATUS

print("\nAVERAGE TRANSACTIONS BY CUSTOMER STATUS")

print(
    df.groupby("Attrition_Flag")[
        ["Total_Trans_Amt", "Total_Trans_Ct"]
    ].mean()
)


# %% AVERAGE INACTIVITY BY CUSTOMER STATUS

print("\nAVERAGE INACTIVITY BY CUSTOMER STATUS")

print(
    df.groupby("Attrition_Flag")[
        ["Months_Inactive_12_mon", "Contacts_Count_12_mon"]
    ].mean()
)


# %% AVERAGE CREDIT LIMIT BY CUSTOMER STATUS

print("\nAVERAGE CREDIT LIMIT BY CUSTOMER STATUS")

print(
    df.groupby("Attrition_Flag")[
        ["Credit_Limit", "Avg_Utilization_Ratio"]
    ].mean()
)


# =============================================================================
# VISUAL COMPARISONS BY CUSTOMER STATUS
# =============================================================================

# %% COMPARE TRANSACTION COUNTS

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Attrition_Flag",
    y="Total_Trans_Ct",
    estimator="mean"
)

plt.title("Average Transactions by Customer Status")
plt.xlabel("Customer Status")
plt.ylabel("Average Transaction Count")
plt.tight_layout()
plt.show()


# %% COMPARE INACTIVITY

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Attrition_Flag",
    y="Months_Inactive_12_mon",
    estimator="mean"
)

plt.title("Average Inactive Months by Customer Status")
plt.xlabel("Customer Status")
plt.ylabel("Average Inactive Months")
plt.tight_layout()
plt.show()


# %% COMPARE CREDIT UTILIZATION

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Attrition_Flag",
    y="Avg_Utilization_Ratio",
    estimator="mean"
)

plt.title("Average Credit Utilization by Customer Status")
plt.xlabel("Customer Status")
plt.ylabel("Average Utilization Ratio")
plt.tight_layout()
plt.show()