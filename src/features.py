import json

import numpy as np
import pandas as pd

from config import FEATURES_PATH

with open(FEATURES_PATH) as f:
    FEATURE_COLUMNS = json.load(f)

PREFIXES = {
    "contract": "NAME_CONTRACT_TYPE_",
    "income_type": "NAME_INCOME_TYPE_",
    "education": "NAME_EDUCATION_TYPE_",
    "family": "NAME_FAMILY_STATUS_",
    "occupation": "OCCUPATION_TYPE_",
    "own_car": "FLAG_OWN_CAR_",
    "own_realty": "FLAG_OWN_REALTY_",
}


def options_for(key):
    """Dropdown choices are read from the model's own column list, so they can never be misspelled."""
    prefix = PREFIXES[key]
    return [c[len(prefix):] for c in FEATURE_COLUMNS if c.startswith(prefix)]


def build_row(inp):
    """inp is a dict from the form. Returns a one-row DataFrame in the exact column order of the model."""
    row = {c: 0.0 for c in FEATURE_COLUMNS}

    income = float(inp["income"])
    credit = float(inp["credit"])
    annuity = float(inp["annuity"])

    row["CNT_CHILDREN"] = float(inp["children"])
    row["AMT_INCOME_TOTAL"] = income
    row["AMT_CREDIT"] = credit
    row["AMT_ANNUITY"] = annuity
    row["AMT_GOODS_PRICE"] = float(inp["goods_price"])
    row["AGE_YEARS"] = float(inp["age_years"])
    row["CREDIT_INCOME_RATIO"] = credit / income
    row["ANNUITY_INCOME_RATIO"] = annuity / income
    row["CREDIT_TERM"] = credit / annuity

    # same logic as in cleaning: unknown employment length -> NaN + flag
    if inp["employed_years"] is None:
        row["EMPLOYED_YEARS"] = np.nan
        row["EMPLOYED_PLACEHOLDER"] = 1.0
    else:
        row["EMPLOYED_YEARS"] = float(inp["employed_years"])
        row["EMPLOYED_PLACEHOLDER"] = 0.0

    # external credit scores can be missing (the model handles NaN)
    for name, key in [("EXT_SOURCE_1", "ext1"), ("EXT_SOURCE_2", "ext2"), ("EXT_SOURCE_3", "ext3")]:
        row[name] = np.nan if inp[key] is None else float(inp[key])

    for key, prefix in PREFIXES.items():
        col = prefix + str(inp[key])
        if col not in row:
            raise ValueError("Unknown option for " + key + ": " + str(inp[key]))
        row[col] = 1.0

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)