# Credit Card Customer Segmentation and Attrition Analysis

**Project 01 | Data Science Portfolio**  
**Dataset:** `BankChurners.csv`  
**Records:** 10,127

## 1. Executive summary

This project explored credit-card customer behaviour and examined how behavioural segments relate to customer attrition. Initial checks found 10,127 records, 23 columns, no missing values and no duplicate rows. K-Means models with three and seven clusters were explored. The seven-cluster solution provided more detailed descriptive profiles, although silhouette scores were low, indicating substantial overlap between groups.

Cluster 0 contributed the largest share of all attrited customers (35.89%). Cluster 4 had the highest within-cluster attrition rate (18.10%), but represented only 1.29% of all attrited customers.

## 2. Objective

Explore whether customers can be grouped by credit and transaction behaviour, then compare those groups with the observed `Attrition_Flag`. This is descriptive analysis, not a causal explanation or an individual churn-prediction model.

## 3. Data quality and preparation

- Original dataset: 10,127 rows and 23 columns.
- Missing values: 0.
- Duplicate rows: 0.
- Removed `CLIENTNUM` from model inputs because it is an identifier.
- Excluded the two precomputed Naive Bayes classifier output columns.
- Retained `Attrition_Flag` for post-clustering analysis, but did not use it to train K-Means.
- 19 behavioural features remained: 14 numerical and five categorical.
- One-hot encoding produced 37 model-input columns.
- StandardScaler was applied to the encoded feature matrix.
- Potential numerical outliers were retained rather than automatically removed.

**Methodological note:** Standardizing one-hot encoded columns can influence their contribution to Euclidean distance. Alternative feature weighting should be explored in future work.

## 4. Exploratory findings

- Existing customers: 8,500 (83.93%).
- Attrited customers: 1,627 (16.07%).
- Mean customer age: approximately 46.33 years.
- Mean transaction amount: approximately 4,404.09.
- Mean transaction count: approximately 64.86.

Attrited customers had lower average transaction amounts (3,095.03 versus 4,654.66) and transaction counts (44.93 versus 68.67), more inactive months (2.693 versus 2.274), and more contacts in the previous 12 months (2.972 versus 2.356). These are associations, not proof of causation.

## 5. K-Means comparison

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 340,452.64 | 0.1020 |
| 3 | 317,470.02 | 0.1033 |
| 4 | 305,945.96 | 0.0895 |
| 5 | 294,136.45 | 0.0982 |
| 6 | 282,697.15 | 0.1088 |
| 7 | 273,267.15 | 0.1177 |

K=7 had the highest silhouette score among the tested values, but the score remained low. This suggests substantial overlap. Inertia decreases as K increases and should not be used alone to select K. K=7 was retained as a more detailed exploratory segmentation, not a proven optimum.

## 6. Seven-cluster profiles

| Cluster | Customers | Avg. credit limit | Avg. transaction amount | Avg. utilization | Attrition rate |
|---:|---:|---:|---:|---:|---:|
| 0 | 3,394 | 3,317.29 | 4,234.13 | 0.39 | 17.21% |
| 1 | 2,677 | 11,446.79 | 4,247.76 | 0.20 | 14.53% |
| 2 | 645 | 17,896.65 | 4,200.03 | 0.14 | 17.52% |
| 3 | 575 | 25,451.94 | 6,674.28 | 0.06 | 15.13% |
| 4 | 116 | 28,416.37 | 7,685.61 | 0.06 | 18.10% |
| 5 | 1,045 | 7,990.63 | 4,107.58 | 0.23 | 16.84% |
| 6 | 1,675 | 4,590.52 | 4,255.28 | 0.33 | 15.34% |

These are descriptive summaries of cluster averages, not formal customer identities.

## 7. Attrition by segment

| Cluster | Attrited customers | Attrition rate | Share of all attrited |
|---:|---:|---:|---:|
| 0 | 584 | 17.21% | 35.89% |
| 1 | 389 | 14.53% | 23.91% |
| 2 | 113 | 17.52% | 6.95% |
| 3 | 87 | 15.13% | 5.35% |
| 4 | 21 | 18.10% | 1.29% |
| 5 | 176 | 16.84% | 10.82% |
| 6 | 257 | 15.34% | 15.80% |

Cluster 4 had the highest attrition rate, but only 21 customers had attrited. Cluster 0 contributed the largest number of attrited customers (584), or 35.89% of all attrited customers. Cluster 1 contributed 23.91%, and Cluster 6 contributed 15.80%.

A bank investigating the largest sources of attrition could begin by examining Clusters 0 and 1, while separately monitoring the elevated rate in Cluster 4.

## 8. PCA

PCA projected the 37-dimensional standardized feature matrix onto two principal components:

- PC1: 11.85% of variance.
- PC2: 6.89%.
- Combined: 18.74%.

The two-dimensional representation therefore shows only a limited share of the variation in the original data. It should not be used alone to judge the full cluster structure.

The full PCA calculation found:
- 20 components to retain 80% variance.
- 23 components to retain 90% variance.
- 26 components to retain 95% variance.

## 9. Business implications

- Investigate Clusters 0 and 1 first when prioritizing the largest contributors to attrition.
- Examine Cluster 4 separately because its attrition rate is highest, while recognizing its small size.
- Review transaction activity, utilization, credit limits and customer-contact patterns as areas for further investigation.
- Do not use these exploratory segments alone to deny credit, change limits or make decisions about individual customers.

## 10. Limitations and next steps

- Low silhouette scores indicate substantial cluster overlap.
- The tested K range was limited to 2–7; K=7 is not proven globally optimal.
- Standardizing binary indicators may influence Euclidean distances.
- The two-dimensional PCA projection retains only 18.74% of variance.
- Attrition comparisons are descriptive and do not establish causality or individual churn risk.
- Future work could test alternative feature weighting, assess cluster stability and build a separately validated supervised attrition model.

## 11. Conclusion

The project demonstrated an exploratory workflow for credit-card customer segmentation: data inspection, feature preparation, K-Means clustering, model comparison, attrition profiling and PCA. The key business observation was that Cluster 0 contributed 35.89% of all attrited customers, while Cluster 4 had the highest segment-level attrition rate but a very small population. These findings provide a starting point for retention investigation, with the results interpreted cautiously given the low silhouette scores and other methodological limitations.

## Reproducibility

The analysis was performed in Python using Pandas, NumPy, Matplotlib, Seaborn and scikit-learn in Spyder. K-Means experiments used `random_state=42` and `n_init=10`. Preserve the final Spyder script, source dataset and generated plots alongside this report.
