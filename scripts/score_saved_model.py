from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from loan_risk.config import ARTIFACT_DIR, DATA_PATH
from loan_risk.inference import load_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score applications with a saved loan default policy artifact.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DATA_PATH,
        help="Path to an applications CSV. It only needs the serving-time application columns.",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ARTIFACT_DIR / "chosen_model.pt",
        help="Path to the saved model artifact produced by the training pipeline.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path for the scored output CSV. Defaults to <input>_scored.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    applications_df = pd.read_csv(args.input_csv)
    policy = load_policy(args.artifact)
    scored_df = policy.score_applications(applications_df)

    output_path = args.output_csv or args.input_csv.with_name(f"{args.input_csv.stem}_scored.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(output_path, index=False)

    print(f"Scored {len(scored_df)} applications with {policy.model_name}")
    print(f"Artifact: {args.artifact}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
