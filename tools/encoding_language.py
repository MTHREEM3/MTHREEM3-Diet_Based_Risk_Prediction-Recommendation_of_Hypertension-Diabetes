import pandas as pd

input_file = r"C:\Users\Vivobook\diet_risk_predictor\fruits_vegetables_drinks.csv"
output_file = r"C:\Users\Vivobook\Downloads\fruits_vegetables_drinks_fixed.xlsx"

# Read the CSV while preserving every byte
df = pd.read_csv(
    input_file,
    encoding="latin1",
    engine="python"
)

def fix_mojibake(text):
    if not isinstance(text, str):
        return text

    try:
        # Repair UTF-8 text incorrectly decoded as Latin-1
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text

# Apply repair to every cell
for column in df.columns:
    df[column] = df[column].apply(fix_mojibake)

# Save as a real Excel file
df.to_excel(output_file, index=False, engine="openpyxl")

print("Fixed file saved to:")
print(output_file)