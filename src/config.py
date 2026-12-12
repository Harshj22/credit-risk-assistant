from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "xgb_model.json"
FEATURES_PATH = ROOT / "models" / "feature_columns.json"
SAMPLE_PATH = ROOT / "data" / "processed" / "X_sample.csv"
ENV_PATH = ROOT / ".env"

LLM_MODEL = "gemini-3.5-flash-lite"