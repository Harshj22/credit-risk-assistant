import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import build_row, options_for
from reasons import build_reasons, load_model
from report import get_client, get_risk_report, get_whatif_text
from whatif import run_scenarios

st.set_page_config(page_title="AI Credit Risk Assistant", page_icon="🛡️", layout="wide")

BANDS = ["Low", "Medium", "High", "Very high"]
BAND_COLORS = {"Low": "#22C55E", "Medium": "#F59E0B", "High": "#F97316", "Very high": "#EF4444"}
BAND_RANGES = {"Low": "under 5%", "Medium": "5-10%", "High": "10-20%", "Very high": "over 20%"}

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.app-header {display:flex; align-items:center; gap:18px; padding:18px 26px; border-radius:16px;
background: linear-gradient(135deg, #14213D 0%, #1B2A4A 55%, #0F3D3E 100%);
border:1px solid #2A3A5C; margin-bottom:22px;}
.app-header h1 {margin:0; padding:0; font-size:1.9rem; color:#F3F6FC; letter-spacing:0.2px;}
.app-header p {margin:4px 0 0 0; color:#9FB0D0; font-size:0.92rem;}
.card {background:#121A2B; border:1px solid #263047; border-radius:14px; padding:18px 22px;}
.card .label {color:#8FA0C0; font-size:0.78rem; text-transform:uppercase; letter-spacing:1.2px;}
.card .value {font-size:2.7rem; font-weight:700; line-height:1.2;}
.pills {display:flex; gap:8px; margin-top:12px; flex-wrap:wrap;}
.pill {padding:5px 12px; border-radius:999px; font-size:0.8rem; border:1px solid #2B3752; color:#6F7F9E;}
.note {color:#7F8FAE; font-size:0.82rem;}
</style>
""",
    unsafe_allow_html=True,
)

LOGO = (
    '<svg width="58" height="58" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#38BDF8"/><stop offset="1" stop-color="#22C55E"/>'
    "</linearGradient></defs>"
    '<path d="M32 4 L56 13 V30 C56 45 46 56 32 60 C18 56 8 45 8 30 V13 Z" fill="url(#g)"/>'
    '<path d="M32 9 L51 16 V30 C51 42 43 51 32 55 C21 51 13 42 13 30 V16 Z" fill="#0B1220"/>'
    '<rect x="21" y="32" width="5" height="12" rx="1.5" fill="#38BDF8"/>'
    '<rect x="29.5" y="26" width="5" height="18" rx="1.5" fill="#22C55E"/>'
    '<rect x="38" y="20" width="5" height="24" rx="1.5" fill="#F59E0B"/>'
    "</svg>"
)

st.markdown(
    '<div class="app-header">' + LOGO + "<div><h1>AI Credit Risk Assistant</h1>"
    "<p>Loan default prediction with explainable reasons and plain-language reports</p></div></div>",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_everything():
    model, explainer = load_model()
    return model, explainer, get_client()


model, explainer, client = load_everything()


def idx(options, preferred):
    return options.index(preferred) if preferred in options else 0


# ---------------- form ----------------
with st.sidebar:
    st.header("Loan application")

    st.subheader("Loan")
    contract = st.selectbox("Loan type", options_for("contract"))
    credit = st.number_input("Loan amount", min_value=10000.0, value=500000.0, step=10000.0)
    annuity = st.number_input("Instalment amount", min_value=1000.0, value=25000.0, step=1000.0)
    goods_price = st.number_input("Price of goods financed", min_value=0.0, value=450000.0, step=10000.0)

    st.subheader("Applicant")
    age = st.number_input("Age (years)", min_value=18, max_value=75, value=35)
    income = st.number_input("Annual income", min_value=10000.0, value=150000.0, step=5000.0)
    children = st.number_input("Number of children", min_value=0, max_value=10, value=0)

    o = options_for("education")
    education = st.selectbox("Education", o, index=idx(o, "Secondary / secondary special"))
    o = options_for("family")
    family = st.selectbox("Family status", o, index=idx(o, "Married"))
    o = options_for("income_type")
    income_type = st.selectbox("Income type", o, index=idx(o, "Working"))
    o = options_for("occupation")
    occupation = st.selectbox("Occupation", o, index=idx(o, "Laborers"))
    o = options_for("own_car")
    own_car = st.selectbox("Owns a car", o, index=idx(o, "N"))
    o = options_for("own_realty")
    own_realty = st.selectbox("Owns real estate", o, index=idx(o, "Y"))

    emp_unknown = st.checkbox("Employment length unknown or not applicable (e.g. pensioner)")
    employed_years = None if emp_unknown else st.number_input(
        "Years in current employment", min_value=0.0, max_value=50.0, value=5.0
    )

    st.subheader("External credit scores (0 to 1)")
    ext_missing = st.checkbox("External scores not available")
    if ext_missing:
        ext1 = ext2 = ext3 = None
    else:
        ext1 = st.slider("External credit score 1", 0.0, 1.0, 0.5, 0.01)
        ext2 = st.slider("External credit score 2", 0.0, 1.0, 0.5, 0.01)
        ext3 = st.slider("External credit score 3", 0.0, 1.0, 0.5, 0.01)

    run = st.button("Assess risk", type="primary", use_container_width=True)

if not run:
    st.info("Fill in the application on the left and click **Assess risk**.")
    st.stop()

inp = {
    "age_years": age, "income": income, "credit": credit, "annuity": annuity,
    "goods_price": goods_price, "children": children, "employed_years": employed_years,
    "ext1": ext1, "ext2": ext2, "ext3": ext3,
    "contract": contract, "income_type": income_type,
    "education": education, "family": family, "occupation": occupation,
    "own_car": own_car, "own_realty": own_realty,
}

row = build_row(inp)
reasons = build_reasons(model, explainer, row)
base, rows = run_scenarios(model, row)

band = reasons["risk_band"]
color = BAND_COLORS[band]
prob = reasons["default_probability_pct"]

pills = ""
for b in BANDS:
    if b == band:
        pills += (
            '<span class="pill" style="background:' + BAND_COLORS[b]
            + ';color:#0B1220;border-color:' + BAND_COLORS[b] + ';font-weight:700;">'
            + b + " (" + BAND_RANGES[b] + ")</span>"
        )
    else:
        pills += '<span class="pill">' + b + " (" + BAND_RANGES[b] + ")</span>"

c1, c2 = st.columns(2)
c1.markdown(
    '<div class="card"><div class="label">Default probability</div>'
    '<div class="value" style="color:' + color + ';">' + str(prob) + "%</div></div>",
    unsafe_allow_html=True,
)
c2.markdown(
    '<div class="card"><div class="label">Risk band</div>'
    '<div class="value" style="color:' + color + ';">' + band + "</div>"
    '<div class="pills">' + pills + "</div></div>",
    unsafe_allow_html=True,
)

st.write("")
tab1, tab2, tab3 = st.tabs(["Risk report", "Why this score", "What-if scenarios"])

with tab1:
    with st.spinner("Writing report..."):
        text, source, note = get_risk_report(client, reasons)
    st.write(text)
    if source == "template":
        st.caption("Simple template shown. Reason: " + note)

with tab2:
    left, right = st.columns(2)
    with left:
        st.subheader("Factors increasing risk")
        st.dataframe(pd.DataFrame(reasons["factors_increasing_risk"]), hide_index=True, use_container_width=True)
    with right:
        st.subheader("Factors reducing risk")
        st.dataframe(pd.DataFrame(reasons["factors_reducing_risk"]), hide_index=True, use_container_width=True)

with tab3:
    table = pd.DataFrame(rows).rename(columns={
        "scenario": "Scenario",
        "default_probability_pct": "Default probability (%)",
        "change_vs_current_pct_points": "Change (points)",
        "direction": "Direction",
    })
    st.dataframe(table, hide_index=True, use_container_width=True)
    with st.spinner("Explaining scenarios..."):
        wtext, wsource, wnote = get_whatif_text(client, base, rows)
    st.write(wtext)
    if wsource == "template":
        st.caption("Simple template shown. Reason: " + wnote)

st.markdown(
    '<p class="note">Model-based estimate. Individual results can move either way, and the effect is usually small. '
    "Model estimates support, and do not replace, the loan officer's judgement.</p>",
    unsafe_allow_html=True,
)
