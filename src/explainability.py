import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def explain_model(model, X_test, feature_names: list):
    os.makedirs("outputs", exist_ok=True)

    print("Calculating SHAP values (this takes ~30 seconds)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    print("Done.")

    return explainer, shap_values


def plot_global_importance(shap_values, X_test, feature_names: list):
    """Which features matter most across ALL transactions?"""

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        show=False
    )
    plt.title("Global feature importance")
    plt.tight_layout()
    plt.savefig("outputs/shap_global.png", dpi=150)
    plt.close()
    print("Saved: outputs/shap_global.png")


def plot_single_transaction(explainer, shap_values, X_test,
                             feature_names: list, index: int):
    """Why was this ONE specific transaction flagged?"""

    print(f"\nExplaining transaction #{index}...")

    # Build a readable series with feature names
    transaction = pd.Series(X_test[index], index=feature_names)

    # Top 5 features pushing towards fraud
    shap_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values[index]
    }).sort_values("shap_value", ascending=False)

    print(f"\nTop features pushing TOWARDS fraud:")
    print(shap_df[shap_df["shap_value"] > 0].head(5).to_string(index=False))

    print(f"\nTop features pushing TOWARDS normal:")
    print(shap_df[shap_df["shap_value"] < 0].tail(5).to_string(index=False))

    # Save force plot
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[index],
            base_values=explainer.expected_value,
            data=X_test[index],
            feature_names=feature_names
        ),
        show=False
    )
    plt.tight_layout()
    plt.savefig(f"outputs/shap_transaction_{index}.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print(f"Saved: outputs/shap_transaction_{index}.png")