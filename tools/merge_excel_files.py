import pandas as pd
from pathlib import Path

# Folder containing your Excel files
input_folder = Path(r"C:\Users\Vivobook\diet_risk_predictor\merge")

# Output file
output_file = Path(
    r"C:\Users\Vivobook\Downloads\merged_myanmar_food_dataset.xlsx"
)

# Find all Excel files
excel_files = list(input_folder.glob("*.xlsx"))

# Exclude the output file if it already exists
excel_files = [
    file for file in excel_files
    if file.name != output_file.name
]

if not excel_files:
    raise FileNotFoundError("No Excel files found.")

dataframes = []

for file in excel_files:
    print(f"Reading: {file.name}")

    df = pd.read_excel(file)

    # Optional: keep track of the source file
    df["source_file"] = file.name

    dataframes.append(df)

# Merge all files vertically
merged_df = pd.concat(
    dataframes,
    ignore_index=True
)

# Save merged dataset
merged_df.to_excel(
    output_file,
    index=False,
    engine="openpyxl"
)

print("\nMerge completed successfully!")
print(f"Total rows: {len(merged_df)}")
print(f"Total columns: {len(merged_df.columns)}")
print(f"Saved to: {output_file}")