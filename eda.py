import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/creditcard.csv")

# Remove duplicates
df = df.drop_duplicates()

print(df["Class"].value_counts())

# -------------------------
# Fraud vs Legit Count
# -------------------------

counts = df["Class"].value_counts()

plt.figure(figsize=(6, 4))

plt.bar(
    ["Legitimate", "Fraud"],
    counts.values
)

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Count")

plt.show()

# -------------------------
# Amount Distribution
# -------------------------

plt.figure(figsize=(8, 5))

plt.hist(df["Amount"], bins=50)

plt.title("Transaction Amount Distribution")
plt.xlabel("Amount")
plt.ylabel("Frequency")

plt.show()