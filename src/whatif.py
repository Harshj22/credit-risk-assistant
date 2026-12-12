SCENARIOS = [
    ("Loan amount -20%", -0.20, 0.0),
    ("Loan amount -40%", -0.40, 0.0),
    ("Income +20%", 0.0, 0.20),
]


def what_if(row_df, loan_change=0.0, income_change=0.0):
    """When the loan changes, the term stays the same, so the instalment
    and the goods price change by the same percentage."""
    new = row_df.copy()
    f = 1 + loan_change
    new["AMT_CREDIT"] = new["AMT_CREDIT"] * f
    new["AMT_ANNUITY"] = new["AMT_ANNUITY"] * f
    new["AMT_GOODS_PRICE"] = new["AMT_GOODS_PRICE"] * f
    new["AMT_INCOME_TOTAL"] = new["AMT_INCOME_TOTAL"] * (1 + income_change)
    new["CREDIT_INCOME_RATIO"] = new["AMT_CREDIT"] / new["AMT_INCOME_TOTAL"]
    new["ANNUITY_INCOME_RATIO"] = new["AMT_ANNUITY"] / new["AMT_INCOME_TOTAL"]
    return new


def prob_pct(model, row_df):
    return float(model.predict_proba(row_df)[:, 1][0]) * 100


def run_scenarios(model, row_df):
    """Returns (current probability in %, list of scenario dicts).
    The direction is decided here by code, not by the LLM."""
    base = round(prob_pct(model, row_df), 1)
    rows = []
    for name, loan_change, income_change in SCENARIOS:
        p = round(prob_pct(model, what_if(row_df, loan_change, income_change)), 1)
        diff = round(p - base, 1)
        if diff >= 0.2:
            direction = "higher"
        elif diff <= -0.2:
            direction = "lower"
        else:
            direction = "about the same"
        rows.append({
            "scenario": name,
            "default_probability_pct": p,
            "change_vs_current_pct_points": diff,
            "direction": direction,
        })
    return base, rows