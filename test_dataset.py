import pandas as pd

df = pd.read_csv("data/creditcard.csv")

print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nClass Distribution:")
print(df["Class"].value_counts())