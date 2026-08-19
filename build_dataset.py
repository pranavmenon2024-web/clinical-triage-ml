import pandas as pd

FIELDS = {
    'AGE':       (16, 18),
    'TEMPF':     (48, 51),
    'PULSE':     (52, 54),
    'RESPR':     (55, 57),
    'BPSYS':     (58, 60),
    'BPDIAS':    (61, 63),
    'POPCT':     (64, 66),
    'IMMEDR':    (67, 68),
    'PAINSCALE': (69, 70),
    'RFV1':      (73, 77),
}

# Parse fixed-width file
records = []
with open('/mnt/user-data/uploads/ed2022', 'r') as f:
    for line in f:
        row = {}
        for name, (start, end) in FIELDS.items():
            row[name] = line[start-1:end].strip()
        records.append(row)

df = pd.DataFrame(records)

# Convert to numeric, then handle sentinel values
for field in FIELDS:
    df[field] = pd.to_numeric(df[field], errors="coerce")
    if field in ["PULSE", "BPDIAS"]:
        df[field] = df[field].replace({998: pd.NA, -9: pd.NA})
    else:
        df[field] = df[field].replace({-9: pd.NA})

# Keep only usable triage labels (1-5)
df = df[df["IMMEDR"].isin([1,2,3,4,5])]

print(f"Shape after filtering: {df.shape}")
print()
print("IMMEDR distribution:")
print(df["IMMEDR"].value_counts().sort_index())
print()
print("Missing values per column:")
print(df.isna().sum())
print()
print(df.describe())

df.to_csv('/home/claude/triage_ml/clean_data.csv', index=False)
