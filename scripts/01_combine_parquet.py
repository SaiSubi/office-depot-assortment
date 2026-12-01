"""Step 1: combine the parquet part files for products and stores into single CSVs.

Input : raw data/<table>/**/part-*.parquet  (flat or nested course layout)
Output: analysis/data/products_raw.csv, analysis/data/stores_raw.csv
sales_weekly (30M rows) stays in parquet; later scripts read it directly.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw data"
OUT = ROOT / "analysis" / "data"                # core analysis tables
MID = OUT / "intermediate"                      # intermediate build files
SUP = OUT / "dq_support"                        # DQ evidence and lookup tables
for d in (MID, SUP):
    d.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def combine(table: str) -> pd.DataFrame:
    parts = sorted((RAW / table).rglob("part-*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    print(f"{table}: {len(parts)} parts -> {df.shape[0]:,} rows x {df.shape[1]} cols")
    return df


if __name__ == "__main__":
    for table in ["products", "stores"]:
        df = combine(table)
        # utf-8-sig so Excel shows special characters correctly
        df.to_csv(MID / f"{table}_raw.csv", index=False, encoding="utf-8-sig")
