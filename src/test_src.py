import json

import numpy as np
import pandas as pd

from config import SAMPLE_PATH
from reasons import load_model, build_reasons
from whatif import run_scenarios
from report import get_client, get_risk_report, get_whatif_text

model, explainer = load_model()
X = pd.read_csv(SAMPLE_PATH)

proba = model.predict_proba(X)[:, 1]
i = int(np.argmax(proba))
row = X.iloc[[i]]

reasons = build_reasons(model, explainer, row)
print("=== REASONS ===")
print(json.dumps(reasons, indent=2))

base, rows = run_scenarios(model, row)
print("\n=== WHAT-IF ===")
print("Current:", base)
for r in rows:
    print(r)

client = get_client()
print("\nGemini client ready:", client is not None)

text, source, note = get_risk_report(client, reasons)
print("\n=== REPORT (source:", source, ") ===")
print(text)
if note:
    print("NOTE:", note)

text2, source2, note2 = get_whatif_text(client, base, rows)
print("\n=== WHAT-IF TEXT (source:", source2, ") ===")
print(text2)
if note2:
    print("NOTE:", note2)