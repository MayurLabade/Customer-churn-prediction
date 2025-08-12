import streamlit as st
import pandas as pd
from src.data_prep import load_customers, load_transactions
from src.features import make_customer_features
from src.models import load_model
import altair as alt

st.set_page_config(page_title="Churn & Sales Dashboard", layout="wide")

@st.cache_data
def load_data():
    customers = load_customers("data/customers.csv")
    trans_path = "data/transactions.csv" if pd.io.common.file_exists("data/transactions.csv") else "data/transactions.xlsx"
    transactions = load_transactions(trans_path, customers_df=customers)
    features = make_customer_features(customers, transactions)
    return customers, transactions, features

customers, transactions, features = load_data()

st.title("Customer Churn Prediction & Sales Dashboard")

# Top row metrics
col1, col2, col3 = st.columns(3)
col1.metric("Customers", len(customers))
col2.metric("Transactions", len(transactions))
col3.metric(
    "Avg Purchase (per txn)",
    f"₹{transactions['amount'].mean():,.2f}" if 'amount' in transactions.columns else "₹0.00"
)

# Monthly sales time series
transactions['date'] = pd.to_datetime(transactions['date'], errors='coerce')
transactions['month'] = transactions['date'].dt.to_period('M')
monthly = transactions.groupby('month')['amount'].sum().reset_index()
monthly['month'] = monthly['month'].astype(str)
st.subheader("Monthly Sales")
chart = alt.Chart(monthly).mark_line(point=True).encode(
    x='month',
    y='amount'
).properties(width=800, height=300)
st.altair_chart(chart, use_container_width=True)

# Churn distribution
st.subheader("Churn distribution")
st.bar_chart(features['churn'].value_counts())

# Predict single customer
st.sidebar.header("Predict churn for a customer")
customer_id = st.sidebar.text_input("Customer ID")
model_choice = st.sidebar.selectbox("Model", ["models/churn_xgb.joblib", "models/churn_lr.joblib"])

highlight_df = None
if st.sidebar.button("Predict"):
    try:
        model = load_model(model_choice)
        row = features.set_index('customer_id').loc[customer_id]
        X = row[['purchase_freq', 'engagement_score', 'subscription_tenure']].values.reshape(1, -1)
        prob = model.predict_proba(X)[0, 1] if hasattr(model, "predict_proba") else None
        pred = int(model.predict(X)[0])
        st.sidebar.write(f"Predicted churn: {pred}")
        st.sidebar.write(f"Churn probability: {prob:.3f}" if prob is not None else "Probability not available")

        highlight_df = row.to_frame().T
        highlight_df['total_amount'] = highlight_df['total_amount'].apply(lambda x: f"₹{x:,.2f}")
    except KeyError:
        st.sidebar.error(f"Customer ID '{customer_id}' not found.")
    except Exception as e:
        st.sidebar.error(f"Error: {e}")

# Top customers table
st.subheader("Top customers by total amount")
top = features.sort_values('total_amount', ascending=False).head(10).copy()
top['total_amount'] = top['total_amount'].apply(lambda x: f"₹{x:,.2f}")

# If searched customer not in top 10, add them to top
if highlight_df is not None and customer_id not in top['customer_id'].values:
    top = pd.concat([highlight_df, top], ignore_index=True)

# Highlight searched row
def highlight_row(s):
    return ['background-color: yellow' if s['customer_id'] == customer_id else '' for _ in s]

# Display table
st.dataframe(
    top[['customer_id', 'total_amount', 'purchase_freq', 'churn']].style.apply(highlight_row, axis=1)
)

# Auto-scroll to the searched customer row
if highlight_df is not None:
    st.markdown(
        f"""
        <script>
            var rows = window.parent.document.querySelectorAll('.stDataFrame table tbody tr');
            rows.forEach(r => {{
                if (r.innerText.includes('{customer_id}')) {{
                    r.scrollIntoView({{behavior: 'smooth', block: 'center'}});
                }}
            }});
        </script>
        """,
        unsafe_allow_html=True
    )
