import pandas as pd
from src.models import load_model
from src.data_prep import load_customers, load_transactions
from src.features import make_customer_features

def predict_for_customer(customer_id, model_path="models/churn_xgb.joblib"):
    customers = load_customers("data/customers.csv")
    transactions = load_transactions("data/transactions.csv")
    features = make_customer_features(customers, transactions)
    features = features.set_index('customer_id')
    if customer_id not in features.index:
        print(f"Customer {customer_id} not found in features.")
        return
    row = features.loc[customer_id]
    model = load_model(model_path)
    X = row[['purchase_freq','engagement_score','subscription_tenure']].values.reshape(1,-1)
    prob = model.predict_proba(X)[0,1] if hasattr(model, "predict_proba") else None
    pred = model.predict(X)[0]
    print(f"Customer {customer_id} -> predicted churn: {pred}, probability: {prob}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python run_predict.py <customer_id>")
    else:
        predict_for_customer(sys.argv[1])
