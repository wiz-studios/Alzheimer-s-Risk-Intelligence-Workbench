from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"


def make_dataset(seed: int, rows: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(55, 91, rows)
    memory_score = rng.normal(65, 16, rows).clip(0, 100)
    cognitive_score = rng.normal(68, 15, rows).clip(0, 100)
    bmi = rng.normal(26, 4.5, rows).clip(16, 45)
    hypertension = rng.binomial(1, 0.34, rows)
    diabetes = rng.binomial(1, 0.22, rows)
    family_history = rng.binomial(1, 0.28, rows)
    physical_activity = rng.choice(["low", "medium", "high"], rows, p=[0.35, 0.45, 0.20])
    education_level = rng.choice(["low", "secondary", "higher"], rows, p=[0.30, 0.45, 0.25])

    risk_score = (
        0.045 * (age - 65)
        - 0.035 * (memory_score - 60)
        - 0.025 * (cognitive_score - 60)
        + 0.65 * hypertension
        + 0.45 * diabetes
        + 0.75 * family_history
        + np.where(physical_activity == "low", 0.45, 0)
        + np.where(education_level == "low", 0.35, 0)
        + rng.normal(0, 0.8, rows)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    target = (probability > 0.5).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "gender": rng.choice(["female", "male"], rows),
            "memory_score": memory_score.round(2),
            "cognitive_score": cognitive_score.round(2),
            "bmi": bmi.round(2),
            "hypertension": hypertension,
            "diabetes": diabetes,
            "family_history": family_history,
            "physical_activity": physical_activity,
            "education_level": education_level,
            "target": target,
        }
    )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for index, seed in enumerate([42, 84, 126], start=1):
        output_path = RAW_DIR / f"data{index}.csv"
        make_dataset(seed).to_csv(output_path, index=False)
        print(f"Created sample dataset: {output_path}")

    print("Sample data is synthetic and must not be used as final real results.")


if __name__ == "__main__":
    main()
