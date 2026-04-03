import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

#Isolation_forest
def train_isolation_forest(X_train):
    print("Training Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        contamination=0.002,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)
    print("Done.")
    return model

def evaluate_isolation_forest(model, X_test, y_test):
    # Isolation Forest outputs: -1 (anomaly) or 1 (normal)
    raw_preds = model.predict(X_test)

    # Remap to 0/1 to match our Class column
    y_pred = np.where(raw_preds == -1, 1, 0)

    # Anomaly score: higher = more anomalous
    y_scores = -model.score_samples(X_test)

    print("\n=== Isolation Forest Results ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_scores):.4f}")

    return y_pred, y_scores


#XGBoost
def train_xgboost(X_train, y_train):
    print("Training XGBoost...")

    # Calculate class imbalance ratio
    n_normal = (y_train == 0).sum()
    n_fraud  = (y_train == 1).sum()
    ratio = n_normal / n_fraud

    print(f"Class ratio (normal/fraud): {ratio:.0f}:1")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=ratio,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print("Done.")
    return model


def evaluate_xgboost(model, X_test, y_test):
    # Get probability of fraud for each transaction
    y_prob = model.predict_proba(X_test)[:, 1]

    # Convert probabilities to binary predictions
    y_pred = (y_prob >= 0.5).astype(int)

    print("\n=== XGBoost Results ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

    return y_pred, y_prob