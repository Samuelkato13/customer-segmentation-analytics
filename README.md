# Credit Card Customer Segmentation & Attrition Analytics

## Project Overview

This project explores customer behaviour and attrition patterns within a credit card customer dataset. It applies exploratory data analysis, data preprocessing, K-Means clustering and Principal Component Analysis (PCA) to identify meaningful customer segments and examine their relationship with customer attrition.

The project demonstrates how data mining and machine learning techniques can support customer analytics and decision-making in financial institutions.

## Objectives

- Understand customer demographics and transaction behaviour.
- Explore patterns associated with customer attrition.
- Prepare numerical and categorical data for machine learning.
- Apply K-Means clustering to identify customer segments.
- Compare attrition patterns across identified segments.
- Use PCA to explore the dimensionality of the dataset.

## Dataset

- Source: Kaggle – Credit Card Customers.
- Records: 10,127 customers.
- Original features: 23 columns.
- Target variable: Attrition_Flag.

The dataset is not included in this repository. Refer to the original Kaggle source for access and usage conditions.

## Methodology

1. Dataset exploration and quality checks.
2. Exploratory data analysis.
3. Data cleaning and feature selection.
4. Categorical encoding and feature standardization.
5. K-Means clustering.
6. Cluster profiling and attrition analysis.
7. Principal Component Analysis.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Spyder IDE

## Key Findings

- Analysed 10,127 customer records.
- Observed an overall customer attrition rate of approximately 16.1%.
- Applied K-Means clustering and investigated different cluster configurations.
- Examined seven customer segments and compared their behavioural characteristics.
- Identified differences in attrition rates and attrition contributions across segments.
- PCA showed that the first two components explained approximately 18.74% of the total variance.

The clustering evaluation also revealed relatively low silhouette scores, suggesting that customer groups overlap and should be interpreted with caution.

## Project Structure

- `analysis/` – Python analysis scripts.
- `visualizations/` – Generated charts.
- `reports/` – Detailed findings and project report.
- `data/` – Dataset access information.

## Limitations

- Clustering results depend on feature selection, scaling and the chosen number of clusters.
- The relatively low silhouette scores indicate limited separation between some customer segments.
- Relationships between customer characteristics and attrition do not establish causation.
- The findings are based on the available dataset and should not automatically be generalized to all financial institutions.

## Future Improvements

- Investigate alternative clustering algorithms.
- Improve cluster validation and interpretation.
- Explore supervised attrition prediction.
- Investigate explainable machine learning techniques.

## Author

Samuel Kato

Data Science | Machine Learning | Financial Analytics
