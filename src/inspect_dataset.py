
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = RAW_DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = RAW_DATA_DIR / "UNSW_NB15_testing-set.csv"

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_dataset(file_path):

    print(f"\nLoading: {file_path.name}")

    df = pd.read_csv(file_path, low_memory=False)

    print("Loaded successfully.")
    return df


# ==========================================
# 3. BASIC INFORMATION
# ==========================================

def basic_information(df, dataset_name):

    print("\n" + "=" * 65)
    print(f"{dataset_name} - BASIC INFORMATION")
    print("=" * 65)

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nDataset Information:")
    df.info()


# ==========================================
# 4. DATA QUALITY ANALYSIS
# ==========================================

def data_quality_analysis(df, dataset_name):

    print("\n" + "=" * 65)
    print(f"{dataset_name} - DATA QUALITY")
    print("=" * 65)

    missing = df.isnull().sum()
    duplicates = df.duplicated().sum()

    print("\nMissing Values:")
    print(missing[missing > 0] if missing.any() else "No missing values.")

    print(f"\nDuplicate Rows: {duplicates:,}")

    print("\nUnique Values Per Column:")
    print(df.nunique())


# ==========================================
# 5. NUMERICAL ANALYSIS
# ==========================================

def numerical_analysis(df, dataset_name):

    print("\n" + "=" * 65)
    print(f"{dataset_name} - NUMERICAL STATISTICS")
    print("=" * 65)

    numerical_df = df.select_dtypes(include="number")

    print(numerical_df.describe().T)


# ==========================================
# 6. ATTACK DISTRIBUTION
# ==========================================

def attack_analysis(df, dataset_name):

    print("\n" + "=" * 65)
    print(f"{dataset_name} - ATTACK DISTRIBUTION")
    print("=" * 65)

    for column in ["label", "attack_cat"]:

        if column in df.columns:

            print(f"\n{column} Distribution:")
            print(df[column].value_counts(dropna=False))

            print(f"\n{column} Percentages:")
            print(
                (df[column].value_counts(normalize=True, dropna=False) * 100)
                .round(2)
            )


# ==========================================
# 7. SAVE ATTACK CHARTS
# ==========================================

def save_attack_charts(df, dataset_name):

    safe_name = dataset_name.lower().replace(" ", "_")

    for column in ["label", "attack_cat"]:

        if column not in df.columns:
            continue

        counts = df[column].value_counts(dropna=False)

        plt.figure(figsize=(12, 6))

        sns.barplot(
            x=counts.index.astype(str),
            y=counts.values
        )

        plt.title(f"{dataset_name} - {column} Distribution")
        plt.xlabel(column)
        plt.ylabel("Number of Records")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        output_file = RESULTS_DIR / f"{safe_name}_{column}.png"

        plt.savefig(output_file, dpi=150)
        plt.close()

        print(f"Chart saved: {output_file}")


# ==========================================
# 8. TRAIN / TEST COMPARISON
# ==========================================

def compare_datasets(train_df, test_df):

    print("\n" + "=" * 65)
    print("TRAINING / TESTING COMPARISON")
    print("=" * 65)

    print(f"Training Shape: {train_df.shape}")
    print(f"Testing Shape:  {test_df.shape}")

    train_columns = set(train_df.columns)
    test_columns = set(test_df.columns)

    print("\nColumns Missing From Testing:")
    print(sorted(train_columns - test_columns))

    print("\nExtra Columns In Testing:")
    print(sorted(test_columns - train_columns))

    if train_columns == test_columns:
        print("\nColumn comparison: PASSED")
    else:
        print("\nColumn comparison: WARNING - Columns differ")


# ==========================================
# 9. SAVE TEXT REPORT
# ==========================================

def save_report(train_df, test_df):

    report_file = RESULTS_DIR / "dataset_inspection_report.txt"

    with open(report_file, "w", encoding="utf-8") as report:

        for name, df in [
            ("TRAINING DATASET", train_df),
            ("TESTING DATASET", test_df)
        ]:

            report.write("\n" + "=" * 60 + "\n")
            report.write(name + "\n")
            report.write("=" * 60 + "\n")

            report.write(f"\nShape: {df.shape}\n")

            report.write("\nData Types:\n")
            report.write(df.dtypes.to_string())

            report.write("\n\nMissing Values:\n")
            report.write(df.isnull().sum().to_string())

            report.write(f"\n\nDuplicate Rows: {df.duplicated().sum()}\n")

            for column in ["label", "attack_cat"]:

                if column in df.columns:

                    report.write(f"\n\n{column} Distribution:\n")
                    report.write(
                        df[column].value_counts(dropna=False).to_string()
                    )

    print(f"\nReport saved: {report_file}")


# ==========================================
# 10. MAIN
# ==========================================

def main():

    print("\nUNSW-NB15 DATASET INSPECTION STARTED")

    if not TRAIN_FILE.exists() or not TEST_FILE.exists():

        print("\nERROR: Training or Testing file not found.")
        return

    train_df = load_dataset(TRAIN_FILE)
    test_df = load_dataset(TEST_FILE)

    basic_information(train_df, "TRAINING DATASET")
    data_quality_analysis(train_df, "TRAINING DATASET")
    numerical_analysis(train_df, "TRAINING DATASET")
    attack_analysis(train_df, "TRAINING DATASET")
    save_attack_charts(train_df, "TRAINING DATASET")

    basic_information(test_df, "TESTING DATASET")
    data_quality_analysis(test_df, "TESTING DATASET")
    numerical_analysis(test_df, "TESTING DATASET")
    attack_analysis(test_df, "TESTING DATASET")
    save_attack_charts(test_df, "TESTING DATASET")

    compare_datasets(train_df, test_df)

    save_report(train_df, test_df)

    print("\n" + "=" * 65)
    print("DATASET INSPECTION COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
