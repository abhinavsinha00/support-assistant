from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "support_queries.csv"
PROCESSED = ROOT / "data" / "processed"
EVALUATION = ROOT / "data" / "evaluation"
DOCUMENTS = ROOT / "documents"
MODELS = ROOT / "models"
MODEL = MODELS / "intent.joblib"
SETTINGS = MODELS / "retrieval.json"
REPORTS = ROOT / "reports"
SEED = 27
INTENTS = ("order_status", "refunds", "payments", "product_information",
           "account_support", "technical_support")
