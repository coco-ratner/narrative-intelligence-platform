import pandas as pd
from pathlib import Path

# Find the project folder
project_root = Path(__file__).resolve().parent.parent
raw_folder = project_root / "data" / "raw"

# Find CSV files
csv_files = list(raw_folder.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV file found in data/raw!")

# Load the first CSV file
file_path = csv_files[0]
df = pd.read_csv(file_path)

print("\n========== DATASET OVERVIEW ==========")

print("\nFile:", file_path.name)
print("Number of articles:", len(df))
print("Number of columns:", len(df.columns))

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== FIRST 5 RECORDS ==========")
print(df.head().to_string())

print("\n========== MISSING DATA ==========")
print(df.isnull().sum())

print("\n========== DATA TYPES ==========")
print(df.dtypes)
