import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    """
    df = pd.read_csv('/Users/pai/Desktop/we/FraudDetectionSystem/data/creditcard.csv')
    return df


def basic_info(df: pd.DataFrame):
    """
    Print basic information about the dataset.
    """
    print("=" * 50)
    print("Dataset Shape")
    print("=" * 50)
    print(df.shape)

    print("\n" + "=" * 50)
    print("Columns")
    print("=" * 50)
    print(df.columns.tolist())

    print("\n" + "=" * 50)
    print("Missing Values")
    print("=" * 50)
    print(df.isnull().sum())

    print("\n" + "=" * 50)
    print("Duplicate Rows")
    print("=" * 50)
    print(df.duplicated().sum())

    print("\n" + "=" * 50)
    print("Data Types")
    print("=" * 50)
    print(df.dtypes)

    print("\n" + "=" * 50)
    print("Class Distribution")
    print("=" * 50)
    print(df["Class"].value_counts())


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows.
    """
    before = len(df)

    df = df.drop_duplicates()

    after = len(df)

    print(f"\nRemoved {before - after} duplicate rows")

    return df


if __name__ == "__main__":

    df = load_data("data/creditcard.csv")

    basic_info(df)

    df = remove_duplicates(df)

    print("\nFinal Shape:", df.shape)