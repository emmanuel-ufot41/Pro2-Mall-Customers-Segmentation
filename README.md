# Mall Customer Segmentation

## Run
    pip install -r requirements.txt
    python train.py                 # EDA charts, model comparison, model.joblib
    uvicorn api:app --reload        # API docs at http://127.0.0.1:8000/docs
    streamlit run app.py

## API example
POST /segment
    [{"age": 25, "annual_income_k": 25, "spending_score": 80}]

## Method
- 200 customers, no missing values or duplicates. Two income values capped by the IQR rule.
- Features are standardised. K-Means, Agglomerative and GMM compared for k=2..10, DBSCAN as a check.
- K-Means, k=5 on income and spending score: silhouette about 0.555, Davies-Bouldin about 0.57.
- Adding age lowers separation (best K-Means silhouette about 0.43 at k=6), so age is used for profiling.
  Scores from different feature sets are only a rough comparison.
- PCA on age, income and spend: PC1 (44%) contrasts age with spending; PC2 (33%) is income.

## Suggested actions (hypotheses to A/B test)
| Segment | Customers | Action |
|---|---|---|
| High income, high spend | 39 | Loyalty perks, early access, premium ranges |
| High income, low spend | 35 | Find out what is missing; targeted premium offers |
| Mid income, mid spend | 81 | Bundles and seasonal campaigns |
| Low income, high spend | 22 | Value deals, rewards, social campaigns |
| Low income, low spend | 23 | Low-cost discount messaging |

## Limitations
Small, single-mall sample. Spending score is an opaque index, and income plus spending score
is only a proxy for purchasing power. Gender is not used for clustering.
