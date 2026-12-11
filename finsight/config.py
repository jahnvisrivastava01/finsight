"""Central configuration: paths, schema, and business assumptions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "real_dataset.csv"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "docs" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# --- schema -----------------------------------------------------------------
RAW_TARGET = "Attrition_Flag"
TARGET = "Churn"                       # 1 = Attrited Customer
ID_COLS = ["CLIENTNUM"]
LEAKAGE_PREFIX = "Naive_Bayes"         # pre-computed classifier outputs shipped with the Kaggle file
REDUNDANT_COLS = ["Avg_Open_To_Buy"]   # == Credit_Limit - Total_Revolving_Bal (exact identity)

NUMERIC_RAW = [
    "Customer_Age", "Dependent_count", "Months_on_book", "Total_Relationship_Count",
    "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]
NUMERIC_ENGINEERED = [
    "Avg_Trans_Amt", "Trans_Ct_per_Active_Month", "Activity_Momentum",
    "Service_Friction", "Products_per_Year", "Spend_to_Limit",
]
NUMERIC_FEATURES = NUMERIC_RAW + NUMERIC_ENGINEERED

# Gender is deliberately NOT a model input; it is only used to audit fairness.
CATEGORICAL_FEATURES = ["Education_Level", "Marital_Status", "Income_Category", "Card_Category"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
AUDIT_GROUPS = ["Gender", "Age_Band"]

INCOME_MAP = {
    "Less than $40K": "Under 40K", "$40K - $60K": "40-60K", "$60K - $80K": "60-80K",
    "$80K - $120K": "80-120K", "$120K +": "120K+", "Unknown": "Unknown",
}
INCOME_ORDER = ["Under 40K", "40-60K", "60-80K", "80-120K", "120K+", "Unknown"]

SEGMENT_FEATURES = [
    "Total_Trans_Amt", "Total_Trans_Ct", "Credit_Limit", "Total_Revolving_Bal",
    "Months_on_book", "Total_Relationship_Count", "Customer_Age",
]


@dataclass
class BusinessAssumptions:
    """Simulated unit economics. These are *assumptions*, not facts from the dataset —
    every number is adjustable in the app so stakeholders can stress-test the conclusion."""
    interchange_rate: float = 0.015      # revenue earned on card spend
    revolving_yield: float = 0.12        # annual interest yield on revolving balance
    horizon_years: float = 3.0           # expected remaining relationship if the customer stays (undiscounted)
    offer_cost: float = 20.0             # cost of one retention outreach/offer ($)
    save_rate: float = 0.25              # P(customer retained | contacted & would have churned)

    def to_dict(self) -> dict:
        return asdict(self)
