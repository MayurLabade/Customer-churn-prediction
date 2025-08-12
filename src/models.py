import joblib
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import classification_report, roc_auc_score

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def train_baseline(df, features=['purchase_freq', 'engagement_score', 'subscription_tenure'], target='churn'):
    X = df[features].fillna(0)
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if y.nunique() > 1 else None
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Logistic Regression results:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) if len(set(y_test)) > 1 else "NA")
    joblib.dump(model, os.path.join(MODEL_DIR, 'churn_lr.joblib'))
    return model, X_test, y_test

def train_xgboost(df, features=['purchase_freq', 'engagement_score', 'subscription_tenure'], target='churn'):
    X = df[features].fillna(0)
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if y.nunique() > 1 else None
    )
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("XGBoost results:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) if len(set(y_test)) > 1 else "NA")

    # Save model
    joblib.dump(model, os.path.join(MODEL_DIR, 'churn_xgb.joblib'))

    # ---- Plot Feature Importance ----
    plt.figure(figsize=(8, 6))
    plot_importance(model, importance_type='weight', xlabel='F Score', ylabel='Features')
    plt.title("XGBoost Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'xgb_feature_importance.png'))
    plt.close()
    print(f"✅ Feature importance plot saved to {os.path.join(MODEL_DIR, 'xgb_feature_importance.png')}")

    return model, X_test, y_test

def load_model(path):
    return joblib.load(path)
