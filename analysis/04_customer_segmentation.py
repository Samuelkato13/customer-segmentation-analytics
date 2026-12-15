"""
PROJECT 01: CUSTOMER ANALYTICS
Script 04 - Customer Segmentation (K-Means)

Purpose:
    Build the first K-Means model (k=3), profile the customer segments,
    compare different numbers of clusters (inertia and silhouette score),
    train the 7-cluster model and study attrition within each cluster.

Requires (created by 03_data_preprocessing.py):
    data/processed/segmentation_clean.csv
    data/processed/X_scaled.csv

Outputs (saved for the next script):
    data/processed/segmentation_clustered.csv
        - cleaned dataset with both cluster assignments
          (Cluster = 3-cluster model, Cluster_7 = 7-cluster model)

Run from the project root:
    python analysis/04_customer_segmentation.py
"""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# %% LOAD PROCESSED DATA

PROCESSED_DIR = Path("data/processed")

segmentation_df = pd.read_csv(PROCESSED_DIR / "segmentation_clean.csv")
X_scaled = pd.read_csv(PROCESSED_DIR / "X_scaled.csv")

# Display settings for wide profile tables
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


# =============================================================================
# SESSION 6: FIRST K-MEANS MODEL (k = 3)
# =============================================================================

# %% TRAIN THE 3-CLUSTER MODEL

# Initialize K-Means with 3 clusters
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train the model and assign customers to clusters
cluster_labels = kmeans.fit_predict(X_scaled)

# Add cluster assignments to our original working dataset
segmentation_df["Cluster"] = cluster_labels

print("\nCUSTOMER DISTRIBUTION ACROSS CLUSTERS")
print(segmentation_df["Cluster"].value_counts().sort_index())

print("\nMODEL INERTIA")
print(kmeans.inertia_)

print("\nCLUSTER CENTROIDS SHAPE")
print(kmeans.cluster_centers_.shape)


# %% UNDERSTANDING CUSTOMER SEGMENTS

cluster_summary = segmentation_df.groupby("Cluster")[
    [
        "Customer_Age",
        "Credit_Limit",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Total_Relationship_Count",
        "Avg_Utilization_Ratio"
    ]
].mean()

print("\nCUSTOMER SEGMENT PROFILES")
print(cluster_summary.round(2))


# %% DISPLAY COMPLETE CUSTOMER SEGMENT PROFILES

print("\nCOMPLETE CUSTOMER SEGMENT PROFILES")
print(cluster_summary.round(2).to_string())

# Add customer counts
print("\nCUSTOMER COUNTS PER CLUSTER")
print(segmentation_df["Cluster"].value_counts().sort_index())


# %% ATTRITION BY CLUSTER (3 CLUSTERS)

# Compare attrition percentages within each cluster
cluster_attrition = pd.crosstab(
    segmentation_df["Cluster"],
    segmentation_df["Attrition_Flag"],
    normalize="index"
) * 100

print("\nATTRITION PERCENTAGES BY CLUSTER")
print(cluster_attrition.round(2))

# Show actual customer counts
print("\nATTRITION CUSTOMER COUNTS")
print(
    pd.crosstab(
        segmentation_df["Cluster"],
        segmentation_df["Attrition_Flag"]
    )
)


# =============================================================================
# MODEL COMPARISON: CHOOSING THE NUMBER OF CLUSTERS
# =============================================================================

# %% INERTIA AND SILHOUETTE SCORE FOR k = 2 TO 7

inertia_values = []
silhouette_values = []

k_values = range(2, 8)

for k in k_values:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    inertia_values.append(model.inertia_)
    silhouette_values.append(
        silhouette_score(X_scaled, labels)
    )

print("K | Inertia | Silhouette")

for k, inertia, silhouette in zip(
    k_values, inertia_values, silhouette_values
):
    print(k, round(inertia, 2), round(silhouette, 4))


# =============================================================================
# SECOND MODEL: 7 CLUSTERS
# =============================================================================

# %% TRAIN THE 7-CLUSTER MODEL

kmeans_7 = KMeans(
    n_clusters=7,
    random_state=42,
    n_init=10
)

labels_7 = kmeans_7.fit_predict(X_scaled)

# Create a separate copy for comparison
segmentation_7 = segmentation_df.copy()
segmentation_7["Cluster_7"] = labels_7

# Customer distribution
print("CUSTOMER DISTRIBUTION")
print(segmentation_7["Cluster_7"].value_counts().sort_index())


# %% CUSTOMER BEHAVIOUR PROFILES (7 CLUSTERS)

features = [
    "Customer_Age",
    "Credit_Limit",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Avg_Utilization_Ratio"
]

print("\nCUSTOMER PROFILES")
print(
    segmentation_7.groupby("Cluster_7")[features]
    .mean()
    .round(2)
    .to_string()
)


# %% ATTRITION PERCENTAGES BY CLUSTER (7 CLUSTERS)

print("\nATTRITION BY CLUSTER")
print(
    (pd.crosstab(
        segmentation_7["Cluster_7"],
        segmentation_7["Attrition_Flag"],
        normalize="index"
    ) * 100).round(2)
)


# %% ACTUAL NUMBER OF ATTRITED CUSTOMERS PER CLUSTER

attrition_counts = pd.crosstab(
    segmentation_7["Cluster_7"],
    segmentation_7["Attrition_Flag"]
)

print(attrition_counts)

# Calculate number and percentage of all attrited customers
attrited = attrition_counts["Attrited Customer"]

attrition_contribution = (
    attrited / attrited.sum()
) * 100

print("\nCONTRIBUTION TO TOTAL ATTRITION")
print(attrition_contribution.round(2))


# %% SAVE OUTPUT FOR SCRIPT 05

segmentation_7.to_csv(PROCESSED_DIR / "segmentation_clustered.csv", index=False)

print("\nSAVED PROCESSED FILE")
print(PROCESSED_DIR / "segmentation_clustered.csv")