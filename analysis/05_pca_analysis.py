"""
PROJECT 01: CUSTOMER ANALYTICS
Script 05 - PCA Analysis

Purpose:
    Use Principal Component Analysis to visualize the seven customer
    clusters in two dimensions, check how much variance the first two
    components explain, and determine how many components are needed to
    retain 80%, 90% and 95% of the variance.

Requires (created by scripts 03 and 04):
    data/processed/X_scaled.csv
    data/processed/segmentation_clustered.csv

Run from the project root:
    python analysis/05_pca_analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA


# %% LOAD PROCESSED DATA

PROCESSED_DIR = Path("data/processed")

X_scaled = pd.read_csv(PROCESSED_DIR / "X_scaled.csv")
segmentation_7 = pd.read_csv(PROCESSED_DIR / "segmentation_clustered.csv")


# =============================================================================
# PCA FOR CLUSTER VISUALIZATION (2 COMPONENTS)
# =============================================================================

# %% REDUCE ALL FEATURES TO 2 PRINCIPAL COMPONENTS

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Create a DataFrame for visualization
pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Cluster": segmentation_7["Cluster_7"]
})

# Check explained variance
print("Explained variance ratio:")
print(pca.explained_variance_ratio_)

print(
    "Total variance explained:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)


# %% VISUALIZE THE SEVEN CLUSTERS

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Cluster",
    palette="tab10",
    alpha=0.6,
    s=25
)

plt.title("Customer Segments Visualized Using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Customer Cluster")
plt.tight_layout()
plt.show()


# =============================================================================
# PCA EXPLAINED VARIANCE: HOW MANY COMPONENTS ARE NEEDED?
# =============================================================================

# %% COMPONENTS NEEDED TO RETAIN 80%, 90% AND 95% OF THE VARIANCE

pca_full = PCA()
pca_full.fit(X_scaled)

cumulative_variance = np.cumsum(
    pca_full.explained_variance_ratio_
)

print("Components needed to retain variance:")

for threshold in [0.80, 0.90, 0.95]:
    components_needed = np.argmax(
        cumulative_variance >= threshold
    ) + 1

    print(
        f"{threshold * 100:.0f}% variance:",
        components_needed,
        "components"
    )


# %% PLOT CUMULATIVE EXPLAINED VARIANCE

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

plt.axhline(y=0.80, linestyle="--", label="80%")
plt.axhline(y=0.90, linestyle="--", label="90%")

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Cumulative Explained Variance")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()