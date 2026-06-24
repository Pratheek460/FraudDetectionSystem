from imblearn.over_sampling import SMOTE
import pandas as pd

from feature_engineering import prepare_data

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Prepare
X_train, X_test, y_train, y_test, scaler = prepare_data(df)

print("Before SMOTE")
print(y_train.value_counts())

# Apply SMOTE
smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE")
print(y_train_balanced.value_counts())