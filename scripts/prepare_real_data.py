from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT_DIR / "data" / "sources"
RAW_DIR = ROOT_DIR / "data" / "raw"

DATA1_SAMPLE_ROWS = 9_591


def prepare_kaggle_global(sample_rows: int = DATA1_SAMPLE_ROWS) -> pd.DataFrame:
    source_path = SOURCE_DIR / "kaggle_alzheimers_prediction_global.zip"
    with zipfile.ZipFile(source_path) as archive:
        with archive.open("alzheimers_prediction_dataset.csv") as file:
            df = pd.read_csv(file)

    diagnosis_column = next(column for column in df.columns if "Diagnosis" in column)
    df = df.copy()
    df["target"] = df[diagnosis_column].map({"No": 0, "Yes": 1}).astype(int)
    df = df.drop(columns=[diagnosis_column])

    if len(df) > sample_rows:
        df = df.groupby("target", group_keys=False).sample(
            frac=sample_rows / len(df),
            random_state=42,
        )
        if len(df) != sample_rows:
            df = df.sample(n=sample_rows, random_state=42)

    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def prepare_oasis() -> pd.DataFrame:
    source_path = SOURCE_DIR / "oasis_cross-sectional.xlsx"
    df = pd.read_excel(source_path)

    df = df.dropna(subset=["CDR"]).copy()
    df["target"] = (df["CDR"] > 0).astype(int)

    columns = ["M/F", "Age", "Educ", "SES", "MMSE", "eTIV", "nWBV", "ASF", "target"]
    df = df[columns].rename(columns={"M/F": "sex"})
    return df


def prepare_darwin() -> pd.DataFrame:
    source_path = SOURCE_DIR / "darwin.zip"
    with zipfile.ZipFile(source_path) as archive:
        with archive.open("data.csv") as file:
            df = pd.read_csv(file)

    df = df.drop(columns=["ID"])
    df["target"] = df["class"].map({"H": 0, "P": 1}).astype(int)
    df = df.drop(columns=["class"])
    return df


def write_source_notes(rows_by_dataset: dict[str, int]) -> None:
    notes_path = ROOT_DIR / "data" / "source_notes.md"
    notes_path.write_text(
        "\n".join(
            [
                "# Real Dataset Notes",
                "",
                "These CSVs are prepared from public datasets for Part B practical development.",
                "Version 5 applies the row-count feedback by sampling the Kaggle source so the prepared total is exactly 10,000 rows.",
                "",
                "| File | Source | Rows | Target definition | Limitation |",
                "| --- | --- | ---: | --- | --- |",
                f"| data1.csv | Kaggle Alzheimer's Prediction Dataset (Global), stratified sample | {rows_by_dataset['data1.csv']} | `Alzheimer's Diagnosis = Yes` | Public Kaggle dataset sampled from the larger source to satisfy the approximate 10,000-row coursework requirement. |",
                f"| data2.csv | OASIS-1 cross-sectional demographic and clinical data | {rows_by_dataset['data2.csv']} | `CDR > 0` | Small subject-level MRI/clinical cohort; predicts dementia classification, not medical diagnosis. |",
                f"| data3.csv | UCI DARWIN handwriting Alzheimer dataset | {rows_by_dataset['data3.csv']} | `P = Alzheimer patient`, `H = healthy control` | Small subject-level handwriting dataset; high-dimensional features. |",
                "",
                f"Prepared total rows: {sum(rows_by_dataset.values())}.",
                "Do not describe these outputs as clinical diagnosis. The system should be described as an academic risk/classification prototype.",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "data1.csv": prepare_kaggle_global(),
        "data2.csv": prepare_oasis(),
        "data3.csv": prepare_darwin(),
    }

    rows_by_dataset = {}
    for filename, df in datasets.items():
        output_path = RAW_DIR / filename
        df.to_csv(output_path, index=False)
        rows_by_dataset[filename] = len(df)
        print(f"Prepared {filename}: {len(df)} rows, {len(df.columns)} columns")

    print(f"Prepared total rows: {sum(rows_by_dataset.values())}")
    write_source_notes(rows_by_dataset)


if __name__ == "__main__":
    main()
