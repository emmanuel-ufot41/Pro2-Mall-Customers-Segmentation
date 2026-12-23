import pandas as pd
import plotly.express as px
import streamlit as st
from segment import INC, SPEND, assign, load

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("Mall Customer Segmentation")
m = st.cache_resource(load)()

file = st.file_uploader("Upload customer CSV (blank uses the project data)", type="csv")
try:
    raw = pd.read_csv(file or "data/Mall_Customers.csv")
except Exception as e:
    st.error(f"Could not read that CSV: {e}"); st.stop()
need = sorted({"Age", INC, SPEND} | set(m["features"]))
missing = [c for c in need if c not in raw.columns]
if missing:
    st.error(f"Missing columns: {', '.join(missing)}"); st.stop()
raw["Age"] = pd.to_numeric(raw["Age"], errors="coerce")
df = assign(raw, m)
if df.empty:
    st.warning("No usable rows found."); st.stop()
if len(df) < len(raw):
    st.warning(f"Skipped {len(raw) - len(df)} rows with missing or invalid values.")

pick = st.multiselect("Segments", sorted(df.Segment.unique()), default=sorted(df.Segment.unique()))
view = df[df.Segment.isin(pick)]
if view.empty:
    st.info("Select at least one segment."); st.stop()

a, b, c = st.columns(3)
a.metric("Customers", len(view))
b.metric("Average income (k$)", f"{view[INC].mean():.1f}")
c.metric("Average spending score", f"{view[SPEND].mean():.1f}")

st.subheader("Segment summary")
table = view.groupby("Segment")[["Age", INC, SPEND]].mean().round(1)
table.insert(0, "Customers", view.Segment.value_counts())
st.dataframe(table, width="stretch")

left, right = st.columns(2)
left.plotly_chart(px.scatter(view, x=INC, y=SPEND, color="Segment", hover_data=["Age"]))
right.plotly_chart(px.scatter_3d(view, x="Age", y=INC, z=SPEND, color="Segment").update_layout(showlegend=False))
st.plotly_chart(px.box(view, x="Segment", y="Age", color="Segment"))

st.download_button("Download segmented CSV", view.to_csv(index=False), "segmented.csv", "text/csv")
