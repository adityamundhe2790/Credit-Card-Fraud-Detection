import pandas as pd

print("=" * 60)
print(" CREDIT CARD FRAUD DETECTION SYSTEM ".center(60, "="))
print("=" * 60)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("data/raw/creditcard.csv")

# =========================================================
# DATASET PREVIEW
# =========================================================

print("\nFirst 5 Rows:\n")
print(df.head())

# =========================================================
# DATASET INFORMATION
# =========================================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:\n")
print(df.columns)

# =========================================================
# MISSING VALUES
# =========================================================

print("\nMissing Values:\n")
print(df.isnull().sum())

# =========================================================
# FRAUD DISTRIBUTION
# =========================================================

print("\nFraud Distribution:\n")
print(df['Class'].value_counts())

print("\nFraud Percentage:")
print((df['Class'].value_counts(normalize=True)) * 100)

# =========================================================
# DATA TYPES
# =========================================================

print("\nDataset Information:\n")
print(df.info())

# =========================================================
# SAVE PROCESSED DATA
# =========================================================

df.to_csv("data/processed/processed_data.csv", index=False)

print("\nProcessed dataset saved successfully.")

print("\nData preprocessing completed successfully.")