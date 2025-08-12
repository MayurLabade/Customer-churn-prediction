import os
from src.data_prep import load_customers, load_transactions, load_products
from src.features import make_customer_features
from src.models import train_baseline, train_xgboost
from src.utils import ensure_dir
from sklearn.utils import resample
import pandas as pd

def find_file(possible_names):
    for name in possible_names:
        if os.path.exists(name):
            return name
    return None

def balance_dataset(df, target_col="churn"):
    df_majority = df[df[target_col] == 0]
    df_minority = df[df[target_col] == 1]
    if len(df_minority) == 0 or len(df_majority) == 0:
        print("⚠ Skipping balancing — one of the classes is missing.")
        return df
    df_minority_upsampled = resample(
        df_minority,
        replace=True,
        n_samples=len(df_majority),
        random_state=42
    )
    df_balanced = pd.concat([df_majority, df_minority_upsampled])
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Dataset balanced: {len(df_majority)} → {len(df_balanced[df_balanced[target_col] == 0])} non-churn, "
          f"{len(df_minority)} → {len(df_balanced[df_balanced[target_col] == 1])} churn.")
    return df_balanced

def main():
    ensure_dir("models")

    # Auto-detect files
    cust_file = find_file([
        "data/customers.csv",
        "data/customers.xlsx",
        "data/customer.csv",
        "data/customer.xlsx"
    ])
    trans_file = find_file([
        "data/transactions.xlsx",
        "data/transactions.csv"
    ])
    prod_file = find_file([
        "data/products.csv",
        "data/products.xlsx"
    ])

    if not cust_file:
        raise FileNotFoundError("No customers.csv/customers.xlsx file found in data/")
    if not trans_file:
        raise FileNotFoundError("No transactions.csv/transactions.xlsx file found in data/")

    print(f"Using customers file: {cust_file}")
    print(f"Using transactions file: {trans_file}")
    if prod_file:
        print(f"Using products file: {prod_file}")
    else:
        print("No products file found — using placeholder data.")

    # ---- IMPORTANT: load customers first, then pass into load_transactions ----
    customers = load_customers(cust_file)
    transactions = load_transactions(trans_file, customers_df=customers)   # <-- pass customers_df here
    products = load_products(prod_file) if prod_file else None

    print("Loaded data: customers", len(customers), "transactions", len(transactions))

    # Feature engineering
    features = make_customer_features(customers, transactions)

    # Churn distribution before balancing
    print("\n📊 Churn Distribution (before balancing):")
    print(features['churn'].value_counts())

    # Balance dataset
    features = balance_dataset(features, target_col="churn")
    print("\nFeature sample after balancing:\n", features.head())

    # Save features for EDA / dashboard
    features.to_csv("data/features_customers.csv", index=False)

    # Train models
    lr_model, X_test, y_test = train_baseline(features)
    xgb_model, X_test2, y_test2 = train_xgboost(features)

    print("✅ Training complete. Models saved to models/")

if __name__ == "__main__":
    main()
