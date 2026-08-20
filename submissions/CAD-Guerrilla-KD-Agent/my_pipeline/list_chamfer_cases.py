import pandas as pd

PARQUET = "data/edit_192_external/parquets/val_edit_text.parquet"

df = pd.read_parquet(PARQUET)

for i, row in df.iterrows():
    text = str(row["request_text"])

    if "chamfer" in text.lower():
        print(f"\nCASE {i}")
        print(text)