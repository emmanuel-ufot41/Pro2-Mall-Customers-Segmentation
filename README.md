# Mall Customer Segmentation with Machine Learning

Data science portfolio project · Clustering, API and dashboard

An end-to-end project that groups **mall customers** by annual income and spending score, profiles each group by age and gender, and serves the model through a **FastAPI** service and a **Streamlit** dashboard.

> **Headline finding.** K-Means with five clusters separates the customers into clearly different income and spending groups (silhouette 0.556, Davies-Bouldin 0.572). The largest group is mid income and mid spend (81 of 200). The sample is small and comes from one mall, so treat the segments as a starting point for testing, not as proven customer behaviour.

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Data](#3-data)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Gaps between the brief and the data](#6-gaps-between-the-brief-and-the-data)
7. [Installation and running](#7-installation-and-running)
8. [FastAPI reference](#8-fastapi-reference)
9. [Streamlit dashboard](#9-streamlit-dashboard)
10. [Automating the data flow](#10-automating-the-data-flow)
11. [Deployment options](#11-deployment-options)
12. [Limitations and next steps](#12-limitations-and-next-steps)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project overview

**Question.** Can customers be split into distinct groups by purchasing behaviour, so that marketing can be tailored to each?

**Pipeline.**

```
CSV data ──> clean ──> cap outliers (IQR) ──> standardise ──> K-Means
                                                                 │
                                                           model.joblib
                                                                 │
                                                  segment.py ──┬──> FastAPI
                                                               └──> Streamlit
```

The API and dashboard share `segment.py`, so both cap, scale and assign customers the same way.

## 2. Repository structure

```
.
├── segment.py           # shared model loading and cluster assignment
├── train.py             # EDA, preprocessing, model comparison, profiling
├── api.py               # FastAPI service
├── app.py               # Streamlit dashboard
├── data/                # Mall_Customers.csv
├── model.joblib         # model, scaler, capping limits and segment names
├── outputs/             # plots and result tables
└── requirements.txt
```

## 3. Data

200 customers, no missing values and no duplicate rows. 112 are female and 88 male.

| Column | Meaning | Range | Used for |
|---|---|---|---|
| `CustomerID` | Row identifier | 1 to 200 | Not used |
| `Gender` | Female or Male | 2 values | EDA and profiling |
| `Age` | Years | 18 to 70 | EDA and profiling |
| `Annual Income (k$)` | Income in thousands of dollars | 15 to 137 | **Clustering** |
| `Spending Score (1-100)` | Score assigned to each customer | 1 to 99 | **Clustering** |

## 4. Methodology

### 4.1 Exploratory analysis
`train.py` saves these charts to `outputs/`:

| File | Shows |
|---|---|
| `distributions.png` | Age, income and spending histograms by gender |
| `pairs.png` | Scatter plots for each feature pair |
| `correlation.png` | Correlation heatmap |
| `boxplots.png` | Standardised values, to spot outliers |
| `pca.png` | Final segments on two principal components |

### 4.2 PCA
PCA is run on standardised age, income and spending score. It is used for insight only, not as model input.

| Component | Variance explained | Age | Income | Spending |
|---|---|---|---|---|
| PC1 | 44.3% | 0.71 | -0.05 | -0.71 |
| PC2 | 33.3% | 0.03 | 1.00 | -0.04 |

PC1 contrasts older, lower-spending customers with younger, higher-spending ones. PC2 is almost entirely income. Together they keep 77.6% of the variation.

### 4.3 Preprocessing
- Duplicate and missing rows are removed (none were found).
- **Outliers:** values beyond 1.5 × IQR are capped, not deleted. Two incomes were capped at 132.75.
- **Scaling:** `StandardScaler`, so income and spending carry equal weight.

### 4.4 Algorithms considered

| Algorithm | How it groups | Trade-off |
|---|---|---|
| K-Means | Nearest cluster centre | Simple and easy to assign new customers; prefers round groups |
| Agglomerative | Merges the closest groups step by step | No direct way to assign new customers in scikit-learn |
| Gaussian Mixture | Probability distributions | Allows elliptical groups; more parameters |
| DBSCAN | Dense regions | Finds noise; sensitive to its settings |

The first three were compared for k = 2 to 10. DBSCAN (`eps=0.4`, `min_samples=5`) was run as a check.

### 4.5 Choosing the number of clusters
The elbow plot, silhouette score and Davies-Bouldin index are saved to `outputs/choose_k.png`. Both scores are best at k = 5 for K-Means.

### 4.6 Metrics
- **Silhouette** (-1 to 1, higher is better): how close customers are to their own cluster compared with the next one.
- **Davies-Bouldin** (0 or more, lower is better): how much clusters overlap.

### 4.7 Segment naming
A cluster's average income or spending is **High** if more than 12 units above the overall average, **Low** if more than 12 below, and **Mid** otherwise. The name also shows its average age.

## 5. Results

### 5.1 Choosing k (K-Means)

| k | Silhouette | Davies-Bouldin |
|---|---|---|
| 2 | 0.286 | 1.304 |
| 3 | 0.467 | 0.715 |
| 4 | 0.495 | 0.709 |
| **5** | **0.556** | **0.572** |
| 6 | 0.541 | 0.652 |
| 7 | 0.529 | 0.711 |
| 8 | 0.457 | 0.759 |
| 9 | 0.457 | 0.752 |
| 10 | 0.451 | 0.729 |

### 5.2 Algorithm comparison at k = 5

| Model | Silhouette | Davies-Bouldin |
|---|---|---|
| K-Means | 0.556 | 0.572 |
| Agglomerative | 0.555 | 0.577 |
| Gaussian Mixture | 0.555 | 0.577 |

The three are practically tied. K-Means was chosen because it is simple and assigns new customers directly.

DBSCAN found 4 clusters and 15 noise points. Its silhouette of 0.478 excludes the noise, so it is not directly comparable.

The full table is in `outputs/model_comparison.csv`.

### 5.3 Feature choice
Adding age lowered the best K-Means silhouette to about 0.43 (k = 6). Scores from different feature sets are only a rough comparison, but two features gave much clearer groups.

### 5.4 Segment profiles

| Segment | Customers | Share | Avg age | Avg income (k$) | Avg score | Female |
|---|---|---|---|---|---|---|
| Mid income, mid spend | 81 | 40.5% | 42.7 | 55.3 | 49.5 | 59.3% |
| High income, high spend | 39 | 19.5% | 32.7 | 86.5 | 82.1 | 53.8% |
| High income, low spend | 35 | 17.5% | 41.1 | 88.2 | 17.1 | 45.7% |
| Low income, low spend | 23 | 11.5% | 45.2 | 26.3 | 20.9 | 60.9% |
| Low income, high spend | 22 | 11.0% | 25.3 | 25.7 | 79.4 | 59.1% |

### 5.5 Suggested actions
These are ideas to A/B test, not proven results.

| Segment | Goal | Action |
|---|---|---|
| High income, high spend | Retain | Loyalty perks, early access, premium ranges |
| High income, low spend | Activate | Survey needs; targeted premium offers |
| Mid income, mid spend | Grow | Bundles and seasonal campaigns |
| Low income, high spend | Engage | Value deals, rewards, social campaigns |
| Low income, low spend | Serve efficiently | Low-cost discount messaging |

## 6. Gaps between the brief and the data

1. Purchasing power is not measured directly; income and spending score are a proxy.
2. The method behind the spending score is not given in the data.
3. There are no missing values, so removal is a safeguard only.
4. There are no transaction dates, purchase amounts or product categories.
5. Gender and age describe the segments but do not form them.

## 7. Installation and running

Tested on **Python 3.12.3**.

```bash
python -m venv venv
# macOS/Linux:   source venv/bin/activate
# Windows (PS):  venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt

python train.py                    # regenerates outputs/ and model.joblib
uvicorn api:app --port 8000        # docs: http://localhost:8000/docs
streamlit run app.py               # second terminal, http://localhost:8501
```

`requirements.txt` is not pinned. Versions used: pandas 3.0.6, scikit-learn 1.9.1, joblib 1.6.0, matplotlib 3.11.2, seaborn 0.13.2, plotly 7.2.0, FastAPI 0.168.4, Uvicorn 0.58.0, Streamlit 1.69.0.

## 8. FastAPI reference

| Method | Endpoint | Description |
|---|---|---|
| POST | `/segment` | Assign a segment to each customer in a JSON list |

| Field | Required | Notes |
|---|---|---|
| `age` | Yes | Whole number, 18 to 100; does not affect the current assignment |
| `annual_income_k` | Yes | 0 or more, in thousands of dollars |
| `spending_score` | Yes | 1 to 100 |

```bash
curl -X POST http://localhost:8000/segment -H "Content-Type: application/json" \
  -d '[{"age":25,"annual_income_k":25,"spending_score":80},{"age":45,"annual_income_k":90,"spending_score":15}]'
```

```json
[
  {"cluster": 2, "segment": "Low income, high spend (avg age 25)"},
  {"cluster": 3, "segment": "High income, low spend (avg age 41)"}
]
```

Invalid inputs return `422`. The body must be a list, even for one customer. Very high incomes are capped before assignment, without a warning. The age in a segment name is the cluster average, not the customer's age.

## 9. Streamlit dashboard

- **Upload:** a CSV with `Age`, `Annual Income (k$)` and `Spending Score (1-100)`. The project data loads if no file is given.
- **Filter:** choose which segments to show.
- **Summary:** customer count, average income, average spending score and a segment table.
- **Charts:** Plotly 2D and 3D scatter plots and an age box plot.
- **Export:** download the segmented rows as a CSV.

Rows with missing or non-numeric income or spending score are skipped with a message. The dashboard does not apply the API's range limits, so check uploaded values first. It loads the model directly, so the API does not need to be running.

## 10. Automating the data flow

**Implemented:** rerunning `python train.py` rebuilds the charts, tables and model from the CSV file.

**Recommended, not yet built**
- Validate new customer records before adding them.
- Retrain on a schedule and review the segments before releasing a new model.
- Track segment sizes over time to detect drift.

Cluster numbers and names can change after retraining, and this README does not update itself.

## 11. Deployment options

- **Streamlit Community Cloud:** connect a GitHub repo and set the main file to `app.py`. Commit `data/` and `model.joblib`.
- **Render, Railway or a VPS:** start the API with `uvicorn api:app --host 0.0.0.0 --port $PORT`.
- The API has no authentication or rate limiting; add both before public use.
- Load only `model.joblib` files you trust, since loading one can run code.

## 12. Limitations and next steps

- Small, single-mall dataset; do not apply the segments elsewhere without checking.
- Cluster stability across samples has not been tested.
- K-Means assigns every customer to a cluster, even unusual ones.
- **Next:** collect purchase history (recency, frequency, value), test stability by resampling, and measure campaign results for each segment.

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and reinstall requirements |
| Errors loading `model.joblib` | Rerun `python train.py` with your installed versions |
| `FileNotFoundError` | Run commands from the project folder |
| Missing columns in the dashboard | Match the column names in section 9 exactly |
| `ERR_ADDRESS_INVALID` | Browse to `localhost`, not `0.0.0.0` |
| Port already in use | Add `--port 8001` (API) or `--server.port 8502` (Streamlit) |

## Disclaimer
Educational project. Segments are based on a small sample and should not be the only basis for business decisions about customers.
