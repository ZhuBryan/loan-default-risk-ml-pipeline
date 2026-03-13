from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from loan_risk.config import DATA_PATH
from loan_risk.data import generate_dataset


def main() -> None:
    dataset = generate_dataset(DATA_PATH)
    print(f"Generated {len(dataset)} rows")
    print(f"Outcomes: {dataset.actual_outcome.value_counts().to_dict()}")
    print(f"Rule decisions: {dataset.rule_based_decision.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
