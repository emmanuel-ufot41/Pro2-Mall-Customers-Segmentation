import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from segment import INC, SPEND, assign

FEATURES = [INC, SPEND]          # add "Age" here to cluster on three features
K = 5 if len(FEATURES) == 2 else 6
NUM = ["Age", INC, SPEND]
out = Path("outputs"); out.mkdir(exist_ok=True)

def save(name):
    plt.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight"); plt.close("all")

# 1. Load and clean
df = pd.read_csv("data/Mall_Customers.csv").drop_duplicates().dropna()

# 2. EDA
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c in zip(ax, NUM):
    sns.histplot(df, x=c, hue="Gender", kde=True, ax=a)
save("distributions")
sns.pairplot(df[NUM + ["Gender"]], hue="Gender"); save("pairs")
sns.heatmap(df[NUM].corr(), annot=True, cmap="vlag", vmin=-1, vmax=1); save("correlation")
sns.boxplot(data=pd.DataFrame(StandardScaler().fit_transform(df[NUM]), columns=NUM)); save("boxplots")

# 3. Outliers (IQR capping, keeps every customer) and scaling
q1, q3 = df[FEATURES].quantile(.25), df[FEATURES].quantile(.75)
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print("Values capped:\n", ((df[FEATURES] < low) | (df[FEATURES] > high)).sum())
scaler = StandardScaler()
X = scaler.fit_transform(df[FEATURES].clip(low, high, axis=1))

pca = PCA(2)
P = pca.fit_transform(StandardScaler().fit_transform(df[NUM]))
print("PCA variance explained:", pca.explained_variance_ratio_.round(3))
print(pd.DataFrame(pca.components_, columns=NUM, index=["PC1", "PC2"]).round(2))

# 4. Choose k and compare algorithms
rows, inertia = [], []
for k in range(2, 11):
    models = {"KMeans": KMeans(k, n_init=25, random_state=42),
              "Agglomerative": AgglomerativeClustering(k),
              "GMM": GaussianMixture(k, n_init=10, random_state=42)}
    for name, mod in models.items():
        lab = mod.fit_predict(X)
        rows.append((name, k, silhouette_score(X, lab), davies_bouldin_score(X, lab)))
    inertia.append(models["KMeans"].inertia_)
res = pd.DataFrame(rows, columns=["model", "k", "silhouette", "davies_bouldin"])
res.to_csv(out / "model_comparison.csv", index=False)

db = DBSCAN(eps=.4, min_samples=5).fit_predict(X)
core = db != -1
print(f"DBSCAN: {len(set(db[core]))} clusters, {(~core).sum()} noise points, "
      f"silhouette without noise {silhouette_score(X[core], db[core]):.3f}")

km = res[res.model == "KMeans"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, y, title in zip(ax, [inertia, km.silhouette, km.davies_bouldin],
                       ["Elbow (inertia)", "Silhouette (higher is better)", "Davies-Bouldin (lower is better)"]):
    a.plot(km.k, y, marker="o"); a.axvline(K, ls="--", c="grey"); a.set(title=title, xlabel="k")
save("choose_k")

# 5. Final model and profiling
model = KMeans(K, n_init=25, random_state=42).fit(X)
df["c"] = model.labels_
prof = df.groupby("c")[NUM].mean()

def level(v, mean):
    return "High" if v > mean + 12 else "Low" if v < mean - 12 else "Mid"

names = {c: f"{level(r[INC], df[INC].mean())} income, {level(r[SPEND], df[SPEND].mean()).lower()} spend "
            f"(avg age {r['Age']:.0f})" for c, r in prof.iterrows()}
bundle = dict(model=model, scaler=scaler, features=FEATURES, low=low, high=high, names=names)
joblib.dump(bundle, "model.joblib")

scored = assign(df.drop(columns="c"), bundle)
scored.to_csv(out / "customers_segmented.csv", index=False)
summary = scored.groupby("Segment")[NUM].mean().round(1)
summary["Customers"] = scored.Segment.value_counts()
summary["% female"] = (scored.Gender.eq("Female").groupby(scored.Segment).mean() * 100).round(1)
summary.to_csv(out / "segment_profiles.csv")
print(summary.to_string())
print(f"Final: silhouette {silhouette_score(X, model.labels_):.3f}, DB {davies_bouldin_score(X, model.labels_):.3f}")

sns.scatterplot(scored, x=INC, y=SPEND, hue="Segment", palette="tab10")
plt.legend(bbox_to_anchor=(1, 1)); save("segments")
sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=scored.Segment, palette="tab10")
plt.legend(bbox_to_anchor=(1, 1)); plt.xlabel("PC1"); plt.ylabel("PC2"); save("pca")
