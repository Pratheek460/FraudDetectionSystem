import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data(df: pd.DataFrame):
    """
    Prepare dataset for model training.
    """

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Features
    X = df.drop("Class", axis=1)

    # Target
    y = df["Class"]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale only the Amount column
    scaler = StandardScaler()

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train["Amount"] = scaler.fit_transform(X_train[["Amount"]])
    X_test["Amount"] = scaler.transform(X_test[["Amount"]])

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler
    )


if __name__ == "__main__":

    df = pd.read_csv("data/creditcard.csv")

    X_train, X_test, y_train, y_test, scaler = prepare_data(df)

    print("Training Shape :", X_train.shape)
    print("Testing Shape  :", X_test.shape)

    print("\nTraining Class Distribution")
    print(y_train.value_counts())

    print("\nTesting Class Distribution")
    print(y_test.value_counts())