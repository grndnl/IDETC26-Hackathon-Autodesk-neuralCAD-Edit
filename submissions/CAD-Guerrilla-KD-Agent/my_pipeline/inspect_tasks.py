import pandas as pd
import re

PARQUET = "data/edit_192_external/parquets/val_edit_text.parquet"

df = pd.read_parquet(PARQUET)


def classify(text):
    t = text.lower()

    if "chamfer" in t:
        return "CHAMFER"

    if "fillet" in t or "round" in t or "radius" in t:
        return "FILLET"

    if "hole" in t or "drill" in t:
        return "HOLE"

    if "slot" in t:
        return "SLOT"

    if "remove" in t or "delete" in t:
        return "REMOVE"

    if (
        "extend" in t
        or "prolong" in t
        or "longer" in t
        or "taller" in t
        or "increase" in t
    ):
        return "RESIZE/EXTEND"

    if "pin" in t or "cylinder" in t:
        return "ADD CYLINDER"

    if "port" in t:
        return "PORT"

    return "OTHER"


print("\n===== ALL 48 REQUESTS =====\n")

counts = {}

for i, row in df.iterrows():

    text = row["request_text"]
    category = classify(text)

    counts[category] = counts.get(category, 0) + 1

    print(
        f"{i:02d} | {category:14s} | {text}"
    )


print("\n===== CATEGORY COUNTS =====")

for category, count in sorted(
    counts.items(),
    key=lambda x: -x[1]
):
    print(f"{category:14s}: {count}")