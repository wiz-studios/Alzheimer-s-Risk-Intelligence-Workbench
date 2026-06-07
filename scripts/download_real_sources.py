from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT_DIR / "data" / "sources"

SOURCES = {
    "kaggle_alzheimers_prediction_global.zip": "https://www.kaggle.com/api/v1/datasets/download/ankushpanday1/alzheimers-prediction-dataset-global",
    "oasis_cross-sectional.xlsx": "https://sites.wustl.edu/oasisbrains/files/2024/04/oasis_cross-sectional-5708aa0a98d82080.xlsx",
    "darwin.zip": "https://archive.ics.uci.edu/static/public/732/darwin.zip",
}


def download(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    context = ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=context, timeout=180) as response:
        output_path.write_bytes(response.read())
    print(f"Downloaded {output_path.name}: {output_path.stat().st_size} bytes")


def main() -> None:
    for filename, url in SOURCES.items():
        output_path = SOURCE_DIR / filename
        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"Already exists: {output_path.name}")
            continue
        download(url, output_path)


if __name__ == "__main__":
    main()
