import pandas as pd
import shap
from xgboost import XGBClassifier

from config import MODEL_PATH

LABELS = {
    "EXT_SOURCE_1": "External credit score 1 (0 to 1, higher is safer)",
    "EXT_SOURCE_2": "External credit score 2 (0 to 1, higher is safer)",
    "EXT_SOURCE_3": "External credit score 3 (0 to 1, higher is safer)",
    "CREDIT_TERM": "Loan amount divided by instalment (repayment length in instalments)",
    "AMT_GOODS_PRICE": "Price of the goods being financed",
    "AMT_ANNUITY": "Instalment amount",
    "AMT_CREDIT": "Loan amount",
    "AMT_INCOME_TOTAL": "Annual income",
    "EMPLOYED_YEARS": "Years in current employment",
    "AGE_YEARS": "Age in years",
    "CREDIT_INCOME_RATIO": "Loan amount divided by annual income",
    "ANNUITY_INCOME_RATIO": "Instalment divided by annual income",
    "CNT_CHILDREN": "Number of children",
    "EMPLOYED_PLACEHOLDER": "Employment length unknown (1 = yes)",
}

PREFIX_NAMES = {
    "OCCUPATION_TYPE_": "Occupation",
    "NAME_INCOME_TYPE_": "Income type",
    "NAME_EDUCATION_TYPE_": "Education",
    "NAME_FAMILY_STATUS_": "Family status",
    "NAME_CONTRACT_TYPE_": "Loan type",
    "FLAG_OWN_CAR_": "Owns car",
    "FLAG_OWN_REALTY_": "Owns real estate",
}

# Gender is never shown to the officer as a reason
HIDDEN_PREFIXES = ("CODE_GENDER",)


def load_model():
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    explainer = shap.TreeExplainer(model)
    return model, explainer


def risk_band(prob):
    """prob is a fraction between 0 and 1."""
    if prob < 0.05:
        return "Low"
    if prob < 0.10:
        return "Medium"
    if prob < 0.20:
        return "High"
    return "Very high"


def describe(feature, value):
    for prefix, name in PREFIX_NAMES.items():
        if feature.startswith(prefix):
            if value != 1:
                return None
            return {"factor": name + ": " + feature[len(prefix):], "customer_value": "yes"}
    v = float(value)
    v = int(v) if v.is_integer() else round(v, 3)
    return {"factor": LABELS.get(feature, feature), "customer_value": v}


def impact(shap_size):
    if shap_size >= 0.5:
        return "strong"
    if shap_size >= 0.15:
        return "moderate"
    return "slight"


def pick(part, n):
    out = []
    for r in part.itertuples():
        d = describe(r.feature, r.value)
        if d is None:
            continue
        d["impact"] = impact(abs(r.shap))
        out.append(d)
        if len(out) == n:
            break
    return out


def build_reasons(model, explainer, row_df, top_n=4):
    prob = float(model.predict_proba(row_df)[:, 1][0])
    sv = explainer.shap_values(row_df)[0]
    c = pd.DataFrame({"feature": row_df.columns, "value": row_df.iloc[0].values, "shap": sv})
    c = c[~c["feature"].str.startswith(HIDDEN_PREFIXES)]

    up = c[c["shap"] > 0].sort_values("shap", ascending=False)
    down = c[c["shap"] < 0].sort_values("shap")

    return {
        "default_probability_pct": round(prob * 100, 1),
        "risk_band": risk_band(prob),
        "factors_increasing_risk": pick(up, top_n),
        "factors_reducing_risk": pick(down, 3),
    }