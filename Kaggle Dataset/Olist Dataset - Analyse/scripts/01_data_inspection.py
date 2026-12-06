from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

for path in sorted(RAW_DIR.glob("*.csv")):
    df = pd.read_csv(path)
    print(f"\n{'=' * 70}\n{path.name}\n{'=' * 70}")
    print(f"Shape: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False))
    print(f"\nDuplicate rows: {df.duplicated().sum():,}")
    print("\nPreview:")
    print(df.head(3).to_string(index=False))
