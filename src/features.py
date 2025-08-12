import pandas as pd

def make_customer_features(customers_df, transactions_df):
    # Ensure date column is in datetime format
    transactions_df['date'] = pd.to_datetime(transactions_df['date'], errors='coerce')

    # Ensure amount exists
    if 'amount' not in transactions_df.columns:
        if 'price' in transactions_df.columns and 'quantity' in transactions_df.columns:
            transactions_df['amount'] = transactions_df['quantity'] * transactions_df['price']
        else:
            transactions_df['amount'] = 0
    
    # Purchase frequency per customer
    freq = transactions_df.groupby('customer_id').size().rename('purchase_freq')
    
    # Aggregate total amount, average amount, and last purchase date
    agg = transactions_df.groupby('customer_id').agg(
        total_amount=('amount', 'sum'),
        avg_amount=('amount', 'mean'),
        last_purchase=('date', 'max')
    )
    
    # Merge customer data with transaction features
    df = customers_df.set_index('customer_id').join(freq).join(agg)
    df = df.reset_index()
    
    # Fill missing values
    df['purchase_freq'] = df['purchase_freq'].fillna(0)
    df['total_amount'] = df['total_amount'].fillna(0)
    df['avg_amount'] = df['avg_amount'].fillna(0)
    
    # Engagement score: normalized combination
    df['engagement_score'] = (
        (df['purchase_freq'] / (1 + df['purchase_freq'].max())) +
        (df['avg_amount'] / (1 + df['avg_amount'].max()))
    ) / 2
    
    # Fallback for subscription_tenure if missing
    if 'subscription_tenure' not in df.columns:
        df['subscription_tenure'] = 12
    
    # If churn column missing, infer based on last purchase date
    if 'churn' not in df.columns:
        cutoff = pd.Timestamp.today() - pd.Timedelta(days=90)
        df['churn'] = (
            (df['last_purchase'] < cutoff) | df['last_purchase'].isna()
        ).astype(int)

    # ---- Recency score calculation ----
    # Fill missing last_purchase with a very old date
    max_possible_days = 365 * 5  # Assume max 5 years ago
    df['days_since_last_purchase'] = (
        pd.Timestamp.today() - df['last_purchase']
    ).dt.days.fillna(max_possible_days)

    max_days = df['days_since_last_purchase'].max() or 1
    df['recency_score'] = 1 - (df['days_since_last_purchase'] / max_days)

    # ---- Final engagement metric ----
    df['final_engagement'] = (
        0.7 * df['engagement_score'] +
        0.3 * df['recency_score']
    )

    return df[['customer_id', 'purchase_freq', 'engagement_score',
               'recency_score', 'final_engagement',
               'subscription_tenure', 'churn',
               'total_amount', 'avg_amount',
               'last_purchase', 'days_since_last_purchase']]
