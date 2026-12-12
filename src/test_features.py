from features import FEATURE_COLUMNS, build_row, options_for
from reasons import load_model

model, _ = load_model()

inp = {
    "age_years": 35, "income": 150000, "credit": 500000, "annuity": 25000,
    "goods_price": 450000, "children": 1, "employed_years": 5,
    "ext1": 0.5, "ext2": 0.5, "ext3": 0.5,
    "contract": "Cash loans", "gender": "F", "income_type": "Working",
    "education": "Secondary / secondary special", "family": "Married",
    "occupation": "Laborers", "own_car": "N", "own_realty": "Y",
}

row = build_row(inp)
print("Row shape:", row.shape)
print("Same columns and order as model:", list(row.columns) == FEATURE_COLUMNS)
print("Default probability:", round(float(model.predict_proba(row)[:, 1][0]) * 100, 1), "%")

inp["ext1"] = inp["ext2"] = inp["ext3"] = 0.1
row2 = build_row(inp)
print("With very low external scores:", round(float(model.predict_proba(row2)[:, 1][0]) * 100, 1), "%")

print("Income types:", options_for("income_type"))
print("Education:", options_for("education"))