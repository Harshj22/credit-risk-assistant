# AI Credit Risk Assistant

Predicts the probability that a loan applicant will default, explains the reasons behind the score, and writes a short plain-language report for the loan officer. A second page shows how the model behaves across a whole portfolio of customers.

**Live app:** (https://credit-risk-assistant-j8jfccqncn99twk4v8rfzk.streamlit.app/)

![Risk result](docs/app_result.png)

## What it does

1. **Risk score.** An XGBoost model gives a default probability and a risk band (Low, Medium, High, Very high).
2. **Reasons.** SHAP values show which factors pushed the risk up or down. Each factor is labelled strong, moderate or slight.
3. **Report.** Google Gemini turns the model output into a short report. The model only reports facts that the code gives it.
4. **What-if.** The loan officer sees how the probability changes if the loan amount is reduced or the income is higher. New probabilities always come from the model, not from the LLM.
5. **Portfolio dashboard.** Risk bands and customer groups, with the SQL (DuckDB) behind each chart.

![What-if](docs/app_whatif.png)
![Dashboard](docs/dashboard.png)

## Data

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) from Kaggle (307,511 loan applications, 8.07% defaulted). Only `application_train.csv` is used.

**The raw data is not in this repository.** To rerun the notebooks, download it from Kaggle and place it in `data/raw/`. The dashboard uses small summary tables of the 61,502 test customers (`data/dashboard/`), not customer-level rows.

## Results (test data, 61,502 customers the model never trained on)

- **AUC 0.764** using 18 selected columns (55 model features after encoding).
- Average predicted default 8.05%, actual 8.07%.

| Risk band | Customers | Actual default rate |
|---|---|---|
| Low (under 5%) | 28,950 | 2.60% |
| Medium (5-10%) | 16,802 | 7.15% |
| High (10-20%) | 10,825 | 14.10% |
| Very high (over 20%) | 4,925 | 30.11% |

Computed from the table above: the Very high band is about 8% of customers and holds roughly 30% of all defaults. The High and Very high bands together are about 26% of customers and hold roughly 61% of defaults.

Most important features (mean absolute SHAP): three external credit scores, then loan amount divided by instalment, price of goods, years employed, instalment amount and age.

## Design decisions

- **No class weights.** A first model with `scale_pos_weight` had the same AUC but an average predicted probability of 40.9%, far above the real 8%. The final model has no class weights, so the probability shown to the officer is realistic.
- **Employment placeholder.** In `DAYS_EMPLOYED`, the value 365243 appears in 55,374 rows (almost all pensioners). It is replaced by a missing value plus a flag column.
- **Rare groups.** Four income types with fewer than 25 rows each were merged into "Other".
- **Gender removed.** Gender was a top-10 feature. Removing it lowered AUC from 0.7653 to 0.7643. The share of customers flagged High or Very high changed from 36.0% to 32.7% for men and from 20.3% to 21.9% for women, so the gap shrank from 15.7 to 10.7 points. Gender is not in the model, the form or the reports.
- **LLM guardrails.** The prompt allows only facts from the data. Every generated text is checked for forbidden words (gender, approve, reject) and for numbers that are not in the data. The what-if text is also checked for missing scenarios and wrong direction words. If a check fails or Gemini is unavailable, the app shows a simple template text instead.

## Limitations

- **Probabilities are not equally accurate for every group.** In the dashboard, the model predicts slightly too much risk for commercial associates and state servants, and slightly too little for the "Working" group.
- **After removing gender, the model under-predicts risk for men by about 0.7 points and over-predicts it for women by about 0.3 points.** Removing gender does not prove fairness: other columns such as occupation or education can act as proxies, and the real default rates differ (10.2% for men, 7.0% for women in the test data). This is a simple check, not a full fairness audit.
- **What-if shows model behaviour, not cause and effect.** Over 1,000 test customers, reducing the loan by 20% lowered the predicted risk for 68.9% of them, with an average change of only -0.43 points. Reducing it by 40% gave -0.87 points (74.2% lower), and +20% income gave -0.15 points (66.4% lower). For some customers the risk does not fall or even rises. Risk is driven mostly by the external credit scores, which an officer cannot change.
- **The automatic text checks are not complete.** They catch forbidden words, numbers that are not in the data, missing what-if scenarios and wrong direction words. They do not catch every wrong claim. Only a few customers were checked by hand, and LLM output varies between runs.
- Trained on one public dataset with 18 of 122 columns. This is a portfolio project, not a production credit system.

## Architecture

```mermaid
flowchart LR
    A[Loan form] --> B[Feature builder]
    B --> C[XGBoost model]
    C --> D[Probability and risk band]
    C --> E[SHAP reasons]
    B --> F[What-if scenarios]
    F --> C
    D --> G[Gemini report]
    E --> G
    G --> H{Checks pass?}
    H -- yes --> I[Report shown]
    H -- no --> J[Template text shown]
```

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, DuckDB, Plotly, Streamlit, Google Gemini (`google-genai`).

## Project structure

```
app/            Streamlit app (main page and dashboard page)
src/            model loading, features, SHAP reasons, what-if, report and checks
notebooks/      EDA, cleaning, model, SHAP, LLM, fairness, final numbers, dashboard data
models/         trained model and feature list
data/dashboard/ summary tables used by the dashboard
```

## Run locally

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root with `GEMINI_API_KEY=your-key`, then:

```
streamlit run app/streamlit_app.py
```

Without a key the app still works and shows template texts instead of Gemini reports. To run the notebooks, also install `ipykernel` and `matplotlib` and download the Kaggle data.