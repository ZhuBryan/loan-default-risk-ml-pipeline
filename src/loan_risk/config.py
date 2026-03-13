from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "loan_applications.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
ARTIFACT_DIR = OUTPUT_DIR / "artifacts"

RANDOM_SEED = 42
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

POSITIVE_CLASS = "defaulted"
NEGATIVE_CLASS = "repaid"
UNLABELED_CLASS = "ongoing"

APPROVED = "approved"
FLAGGED = "flagged_for_review"
DENIED = "denied"

PLOT_STYLE = "seaborn-v0_8-whitegrid"
