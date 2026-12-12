from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Portfolio Dashboard", page_icon="📊", layout="wide")

DIR = Path(__file__).resolve().parent.parent.parent / "data" / "dashboard"
BAND_ORDER = ["Low", "Medium", "High", "Very high"]
BAND_COLORS = {"Low": "#22C55E", "Medium": "#F59E0B", "High": "#F97316", "Very high": "#EF4444"}
SEGMENT_TYPES = ["Income type", "Education", "Occupation", "Family status", "Loan type"]


@st.cache_data
def load(name):
    return pd.read_csv(DIR / name)


st.title("Portfolio Dashboard")
st.caption(
    "Summary of the test customers (the model never trained on them). "
    "Predictions come from the final model without gender. Only aggregated numbers are shown."
)

for f in ["overall_summary.csv", "band_summary.csv", "segment_summary.csv"]:
    if not (DIR / f).exists():
        st.error("Missing file: " + f)
        st.stop()

overall = load("overall_summary.csv").iloc[0]
band_df = load("band_summary.csv")
seg_df = load("segment_summary.csv")

con = duckdb.connect()
con.register("band_df", band_df)
con.register("seg_df", seg_df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", format(int(overall["customers"]), ","))
c2.metric("Actual default rate", str(overall["actual_default_pct"]) + "%")
c3.metric("Avg predicted probability", str(overall["avg_predicted_pct"]) + "%")
c4.metric("Very high risk customers", format(int(overall["very_high_customers"]), ","))

st.subheader("Do the risk bands match reality?")
sql_band = "SELECT risk_band, customers, actual_default_pct, avg_predicted_pct FROM band_df"
band = con.execute(sql_band).df()
band["risk_band"] = pd.Categorical(band["risk_band"], BAND_ORDER, ordered=True)
band = band.sort_values("risk_band")

left, right = st.columns(2)
fig1 = px.bar(band, x="risk_band", y="customers", color="risk_band",
              color_discrete_map=BAND_COLORS, template="plotly_dark",
              title="Customers per risk band")
fig1.update_layout(showlegend=False, xaxis_title="", yaxis_title="Customers")
left.plotly_chart(fig1, use_container_width=True)

fig2 = px.bar(band, x="risk_band", y="actual_default_pct", color="risk_band",
              color_discrete_map=BAND_COLORS, template="plotly_dark", text="actual_default_pct",
              title="Actual default rate per risk band (%)")
fig2.update_layout(showlegend=False, xaxis_title="", yaxis_title="Actual default %")
right.plotly_chart(fig2, use_container_width=True)

st.dataframe(band, hide_index=True, use_container_width=True)
with st.expander("SQL used"):
    st.code(sql_band, language="sql")

st.subheader("Which customer groups are riskier?")
a, b = st.columns([2, 1])
seg_name = a.selectbox("Group by", SEGMENT_TYPES)
min_n = b.number_input("Minimum customers per group", min_value=100, value=500, step=100)

sql_seg = (
    "SELECT segment, customers, actual_default_pct, avg_predicted_pct FROM seg_df "
    "WHERE segment_type = '" + seg_name + "' AND customers >= " + str(int(min_n)) + " "
    "ORDER BY actual_default_pct DESC"
)
seg = con.execute(sql_seg).df()

if seg.empty:
    st.warning("No group has that many customers. Lower the minimum.")
else:
    fig3 = px.bar(seg, x="actual_default_pct", y="segment", orientation="h",
                  template="plotly_dark", text="actual_default_pct",
                  title="Actual default rate by " + seg_name.lower() + " (%)")
    fig3.update_layout(yaxis_title="", xaxis_title="Actual default %",
                       yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig3, use_container_width=True)
    st.dataframe(seg, hide_index=True, use_container_width=True)

with st.expander("SQL used"):
    st.code(sql_seg, language="sql")

st.caption(
    "Groups with few customers are hidden because their default rates are unreliable. "
    "Differences between groups describe this dataset, not cause and effect."
)