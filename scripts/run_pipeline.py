from pathlib import Path
import pprint
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from loan_risk.pipeline import run_pipeline


def main() -> None:
    summary = run_pipeline()
    pprint.pp(summary)


if __name__ == "__main__":
    main()
