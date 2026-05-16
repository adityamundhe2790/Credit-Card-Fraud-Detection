import pandas as pd
import joblib

print("=" * 60)
print(" CREDIT CARD FRAUD PREDICTION SYSTEM ".center(60, "="))
print("=" * 60)

# =========================================================
# LOAD TRAINED MODEL
# =========================================================

model = joblib.load("models/fraud_model.pkl")

print("\nModel Loaded Successfully")

# =========================================================
# LOAD SAMPLE DATA
# =========================================================

df = pd.read_csv("data/raw/creditcard.csv")

# Remove target column
sample_data = df.drop("Class", axis=1)

# Take one sample transaction
sample = sample_data.iloc[[0]]

print("\nSample Transaction:\n")
print(sample)

# =========================================================
# MAKE PREDICTION
# =========================================================

prediction = model.predict(sample)

# =========================================================
# OUTPUT RESULT
# =========================================================

if prediction[0] == 0:
    print("\nTransaction is NON-FRAUD")
else:
    print("\nTransaction is FRAUD")