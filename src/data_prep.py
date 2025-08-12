import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.utils import safe_read_csv


def load_customers(path="data/customers.csv"):
    # Auto-detect Excel or CSV
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = safe_read_csv(path)

    # Normalize column names (lowercase, no spaces)
    df.columns = [c.strip().replace(" ", "").lower() for c in df.columns]

    # --- NEW: normalize customer_id if exists ---
    if 'customer_id' in df.columns:
        df['customer_id'] = df['customer_id'].astype(str).str.strip().str.lower()
    if 'customerid' in df.columns:
        df['customerid'] = df['customerid'].astype(str).str.strip().str.lower()

    # If Telco dataset (customerID, Churn)
    if 'customerid' in df.columns and 'churn' in df.columns:
        df = df.rename(columns={'customerid': 'customer_id'})
        df['churn'] = df['churn'].map({'Yes': 1, 'No': 0})
        if 'tenure' in df.columns:
            df['subscription_tenure'] = df['tenure']
        if 'monthlycharges' in df.columns:
            df['avg_monthly_charge'] = df['monthlycharges']
        df_simple = df[['customer_id'] + [c for c in ['subscription_tenure', 'avg_monthly_charge', 'churn'] if c in df.columns]]
        df_simple = df_simple.fillna(0)
        return df_simple

    # Generic: look for customer_id + churn
    if 'customer_id' in df.columns and 'churn' in df.columns:
        return df

    # If e-commerce file with no churn but last purchase date
    if 'customerid' in df.columns and 'lastpurchasedate' in df.columns:
        df = df.rename(columns={'customerid': 'customer_id', 'lastpurchasedate': 'last_purchase_date'})
        df['last_purchase_date'] = pd.to_datetime(df['last_purchase_date'], errors='coerce')
        cutoff = pd.Timestamp.today() - pd.Timedelta(days=90)
        df['churn'] = (~(df['last_purchase_date'] >= cutoff)).astype(int)
        df['subscription_tenure'] = np.random.randint(1, 36, size=len(df))
        df['avg_monthly_charge'] = np.random.uniform(10, 200, size=len(df))
        return df[['customer_id', 'subscription_tenure', 'avg_monthly_charge', 'churn']]

    # Fallback
    expected = ['customer_id', 'purchase_freq', 'engagement_score', 'subscription_tenure', 'churn']
    missing = [c for c in expected if c not in df.columns]
    if missing:
        for c in missing:
            if c == 'churn':
                df[c] = 0
            elif c in ('purchase_freq', 'subscription_tenure'):
                df[c] = np.random.randint(1, 20, size=len(df))
            else:
                df[c] = np.random.random(size=len(df))
    return df[expected]


def load_transactions(path="data/transactions.csv", customers_df=None):
    # Prefer CSV if exists to avoid openpyxl dependency in Streamlit Cloud
    csv_path = "data/transactions.csv"
    excel_path = "data/transactions.xlsx"

    if os.path.exists(csv_path):
        df = safe_read_csv(csv_path)
    elif os.path.exists(excel_path):
        try:
            import openpyxl
            xls = pd.ExcelFile(excel_path, engine="openpyxl")
            df_list = []
            for sheet in xls.sheet_names:
                try:
                    df_list.append(pd.read_excel(excel_path, sheet_name=sheet, engine="openpyxl"))
                except Exception as e:
                    print(f"Skipping sheet {sheet}: {e}")
            df = pd.concat(df_list, ignore_index=True)
        except ImportError:
            raise ImportError(
                "The file is in Excel format but 'openpyxl' is not installed. "
                "Either install openpyxl or upload transactions.csv instead."
            )
    else:
        raise FileNotFoundError("No transactions.csv or transactions.xlsx found in data/.")

    # Normalize column names
    df.columns = [c.strip().replace(" ", "").lower() for c in df.columns]

    # --- NEW: normalize customer_id if exists ---
    if 'customer_id' in df.columns:
        df['customer_id'] = df['customer_id'].astype(str).str.strip().str.lower()
    if 'customerid' in df.columns:
        df['customerid'] = df['customerid'].astype(str).str.strip().str.lower()

    rename_map = {}
    if 'invoice' in df.columns:
        rename_map['invoice'] = 'transaction_id'
    if 'invoiceno' in df.columns:
        rename_map['invoiceno'] = 'transaction_id'
    if 'customerid' in df.columns:
        rename_map['customerid'] = 'customer_id'
    if 'stockcode' in df.columns:
        rename_map['stockcode'] = 'product_id'

    df = df.rename(columns=rename_map)

    # --- FIX: Ensure 'amount' is calculated from correct price column ---
    if 'quantity' in df.columns:
        if 'unitprice' in df.columns:
            df['amount'] = df['quantity'] * df['unitprice']
        elif 'price' in df.columns:
            df['amount'] = df['quantity'] * df['price']
        elif 'amount' not in df.columns:
            df['amount'] = np.random.uniform(10, 200, size=len(df))
    elif 'amount' not in df.columns:
        df['amount'] = np.random.uniform(10, 200, size=len(df))
    else:
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0)

    # --- DEMO FIX: ensure customer IDs match customers_df ---
    if customers_df is not None and 'customer_id' in customers_df.columns:
        cust_ids = customers_df['customer_id'].unique()
        df['customer_id'] = np.random.choice(cust_ids, size=len(df))

    # Date column
    if 'invoicedate' in df.columns:
        df['date'] = pd.to_datetime(df['invoicedate'], errors='coerce')
    elif 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    else:
        df['date'] = pd.Timestamp.today()

    # Ensure required IDs
    if 'product_id' not in df.columns:
        df['product_id'] = np.random.randint(1, 50, size=len(df))
    if 'transaction_id' not in df.columns:
        df['transaction_id'] = range(1, len(df) + 1)
    if 'customer_id' not in df.columns:
        df['customer_id'] = np.random.randint(1000, 9999, size=len(df))

    return df[['transaction_id', 'customer_id', 'product_id', 'amount', 'date']]


def load_products(path="data/products.csv"):
    try:
        if path and path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(path)
        else:
            df = safe_read_csv(path)
    except FileNotFoundError:
        # Placeholder product data
        df = pd.DataFrame({
            'product_id': list(range(1, 51)),
            'product_name': [f"product_{i}" for i in range(1, 51)],
            'category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports'], 50)
        })

    df.columns = [c.strip().replace(" ", "").lower() for c in df.columns]
    if 'product_id' not in df.columns and 'stockcode' in df.columns:
        df = df.rename(columns={'stockcode': 'product_id', 'description': 'product_name'})
    return df
