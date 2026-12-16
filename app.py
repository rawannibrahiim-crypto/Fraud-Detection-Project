import os
import csv
import uuid
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st



# =========================================================
# 1. Page configuration and file paths
# =========================================================

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "best_fraud_detection_pipeline(1).joblib")
FULL_DATA_FILE = os.path.join(BASE_DIR, "financial_txns.csv")
SAMPLE_DATA_FILE = os.path.join(BASE_DIR, "financial_txns_sample.csv")
DATA_FILE = FULL_DATA_FILE if os.path.exists(FULL_DATA_FILE) else SAMPLE_DATA_FILE
HISTORY_FILE = os.path.join(BASE_DIR, "transaction_history.csv")

# The model was trained with these 17 features.
MODEL_FEATURES = [
    "type",
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_diff",
    "dest_balance_diff",
    "orig_balance_error",
    "dest_balance_error",
    "orig_drained",
    "dest_was_empty",
    "amount_to_balance_ratio",
    "hour_of_day",
    "day",
    "dest_is_merchant"
]

DASHBOARD_COLUMNS = [
    "step", "type", "amount", "isFraud", "isFlaggedFraud"
]

GLOBAL_XAI_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "nameDest"
]


# =========================================================
# 2. Shared functions
# =========================================================

def engineer_features(data):
    """Build exactly the 17 model features from raw transaction fields."""
    data = data.copy()

    required = [
        "type", "step", "amount", "oldbalanceOrg",
        "newbalanceOrig", "oldbalanceDest", "newbalanceDest"
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required transaction fields: {missing}")

    data["orig_balance_diff"] = (
        data["oldbalanceOrg"] - data["newbalanceOrig"]
    )
    data["dest_balance_diff"] = (
        data["newbalanceDest"] - data["oldbalanceDest"]
    )
    data["orig_balance_error"] = (
        data["orig_balance_diff"] - data["amount"]
    )
    data["dest_balance_error"] = (
        data["dest_balance_diff"] - data["amount"]
    )
    data["orig_drained"] = (data["newbalanceOrig"] == 0).astype(int)
    data["dest_was_empty"] = (data["oldbalanceDest"] == 0).astype(int)
    data["amount_to_balance_ratio"] = (
        data["amount"] / (data["oldbalanceOrg"] + 1e-5)
    )
    data["hour_of_day"] = data["step"] % 24
    data["day"] = data["step"] // 24

    if "dest_is_merchant" not in data.columns:
        if "nameDest" in data.columns:
            data["dest_is_merchant"] = (
                data["nameDest"].astype(str).str.startswith("M")
            ).astype(int)
        elif "destination_type" in data.columns:
            data["dest_is_merchant"] = (
                data["destination_type"].astype(str).str.lower() == "merchant"
            ).astype(int)
        else:
            raise ValueError(
                "Destination type is missing. Provide nameDest or destination_type."
            )

    return data[MODEL_FEATURES]


def get_positive_class_shap(shap_values, expected_rows, expected_features):
    """Normalize common SHAP output formats to (rows, features) for class 1."""
    if isinstance(shap_values, list):
        if len(shap_values) > 1:
            values = shap_values[1]
        else:
            values = shap_values[0]
    else:
        values = shap_values

    values = getattr(values, "values", values)
    values = __import__("numpy").asarray(values)

    if values.ndim == 3:
        # Common formats: (rows, features, classes) or
        # (classes, rows, features).
        if values.shape[0] == expected_rows and values.shape[1] == expected_features:
            values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
        elif values.shape[1] == expected_rows and values.shape[2] == expected_features:
            values = values[1] if values.shape[0] > 1 else values[0]
        else:
            raise ValueError(f"Unexpected 3D SHAP output shape: {values.shape}")

    if values.ndim == 1:
        values = values.reshape(1, -1)

    if values.shape != (expected_rows, expected_features):
        raise ValueError(
            f"SHAP output shape {values.shape} does not match "
            f"({expected_rows}, {expected_features})."
        )
    return values


def get_transformed_data(preprocessor, raw_features):
    transformed = preprocessor.transform(raw_features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return transformed


def get_feature_names(preprocessor, transformed):
    try:
        names = preprocessor.get_feature_names_out()
        if len(names) == transformed.shape[1]:
            return names
    except Exception:
        pass
    return [f"Feature {i + 1}" for i in range(transformed.shape[1])]


def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            history = pd.read_csv(HISTORY_FILE)
            return history
        except Exception:
            st.warning(
                "The saved transaction history could not be read. "
                "A new history will be created when you save a transaction."
            )
    return pd.DataFrame()


def save_transaction(record):
    """Append a checked transaction to the local CSV history file."""
    new_record = pd.DataFrame([record])
    file_exists = os.path.exists(HISTORY_FILE)
    new_record.to_csv(
        HISTORY_FILE,
        mode="a",
        header=not file_exists,
        index=False
    )


# =========================================================
# 3. Load model and dashboard data
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_dashboard_dataset():
    """Load only the columns needed for dashboard statistics from the CSV."""
    return pd.read_csv(
        DATA_FILE,
        usecols=DASHBOARD_COLUMNS,
        low_memory=False
    )


@st.cache_data
def load_global_xai_sample(sample_size=500):
    """Take a sample from the CSV without loading the full file into memory."""
    required_columns = GLOBAL_XAI_COLUMNS
    sampled_chunks = []

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            DATA_FILE,
            usecols=required_columns,
            chunksize=100_000,
                low_memory=False
        )
    ):
        if not chunk.empty:
            take = min(100, len(chunk))
            sampled_chunks.append(
                chunk.sample(n=take, random_state=42 + chunk_number)
            )

    if not sampled_chunks:
        raise ValueError("No rows could be sampled from the CSV dataset.")

    sampled = pd.concat(sampled_chunks, ignore_index=True)
    if len(sampled) > sample_size:
        sampled = sampled.sample(n=sample_size, random_state=42)

    return sampled.reset_index(drop=True)


try:
    model = load_model()
except Exception as error:
    st.error(
        f"Could not load the model: {error}\n\n"
        "Check that best_fraud_detection_pipeline(1).joblib is in the same "
        "folder as app.py, and that the filename matches exactly."
    )
    st.stop()

if os.path.exists(DATA_FILE):
    try:
        df = load_dashboard_dataset()
    except Exception as error:
        df = None
        st.sidebar.warning(f"Could not load dataset CSV: {error}")
else:
    df = None


# Check the expected pipeline structure early.
try:
    preprocessor = model.named_steps["preprocessor"]
    trained_estimator = model.named_steps["model"]
except Exception as error:
    st.error(
        "The saved model does not have the expected pipeline steps "
        "'preprocessor' and 'model'. Check the training pipeline. "
        f"Details: {error}"
    )
    st.stop()


# =========================================================
# 4. Navigation
# =========================================================

st.sidebar.title("💳 Fraud Detection")
st.sidebar.caption("AI-Powered Financial Risk Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Transaction Risk Checker",
        "Global Explainable AI",
        "Transaction History & Alerts",
        "Chatbot"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Model: best_fraud_detection_pipeline(1).joblib")
st.sidebar.caption(f"Dataset: {os.path.basename(DATA_FILE)}")


# =========================================================
# 5. Dashboard Overview (original dashboard retained)
# =========================================================

if page == "Dashboard Overview":

    st.title("📊 Dashboard Overview")
    st.caption("Financial Fraud Detection - Dataset Analytics")

    if df is None:
        st.warning(
            "`financial_txns.csv` (503 MB) is not included in the cloud repository "
            "due to GitHub's 100 MB file size limit.\n\n"
            "You can still use **Transaction Risk Checker** (with Local SHAP) "
            "and **Transaction History & Alerts** right now, or run locally with "
            "`financial_txns.csv` in the project folder to view full dataset analytics."
        )
        st.stop()

    total_transactions = len(df)
    fraud_count = int(df["isFraud"].sum())
    non_fraud_count = total_transactions - fraud_count
    flagged_count = int(df["isFlaggedFraud"].sum())

    fraud_rate = (
        fraud_count / total_transactions * 100
        if total_transactions > 0 else 0
    )

    st.info(
        "All statistics below are calculated directly "
        "from the original financial transaction dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{total_transactions:,}")
    col2.metric("Fraud Transactions", f"{fraud_count:,}")
    col3.metric("Non-Fraud Transactions", f"{non_fraud_count:,}")
    col4.metric("Fraud Rate", f"{fraud_rate:.3f}%")

    st.divider()
    st.subheader("Transaction Classification")

    distribution = pd.DataFrame({
        "Category": ["Fraud", "Non-Fraud"],
        "Transactions": [fraud_count, non_fraud_count]
    })

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(distribution.set_index("Category"))

    with col2:
        st.metric("Flagged Fraud Transactions", f"{flagged_count:,}")
        st.caption(
            "Flagged Fraud represents transactions marked "
            "by the dataset's original flag."
        )
        st.metric("Fraud Transactions", f"{fraud_count:,}")
        st.metric("Non-Fraud Transactions", f"{non_fraud_count:,}")

    st.divider()
    st.subheader("Transactions by Type")

    type_counts = (
        df["type"]
        .value_counts()
        .rename_axis("Transaction Type")
        .reset_index(name="Number of Transactions")
    )

    st.bar_chart(type_counts.set_index("Transaction Type"))

    st.divider()
    st.subheader("Fraud Analysis by Transaction Type")

    fraud_by_type = (
        df.groupby("type")["isFraud"]
        .agg(["sum", "count"])
        .reset_index()
    )

    fraud_by_type.columns = [
        "Transaction Type",
        "Fraud Transactions",
        "Total Transactions"
    ]

    fraud_by_type["Non-Fraud Transactions"] = (
        fraud_by_type["Total Transactions"]
        - fraud_by_type["Fraud Transactions"]
    )

    st.dataframe(
        fraud_by_type,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("Dataset Information")
    st.write(f"**Dataset file:** `{os.path.basename(DATA_FILE)}`")
    st.write(f"**Total records:** {total_transactions:,}")
    st.write("**Fraud label:** `isFraud`")
    st.write("**Flag label:** `isFlaggedFraud`")
    st.caption(
        "Dataset statistics describe the original labeled data. "
        "They are separate from predictions made by the trained model."
    )


# =========================================================
# 6. Transaction Risk Checker + Local SHAP
# =========================================================

elif page == "Transaction Risk Checker":

    st.title("💳 Transaction Risk Checker")
    st.caption("Enter transaction details to estimate fraud risk.")

    st.info(
        "The prediction is produced by the saved machine-learning pipeline. "
        "The Fraud Score is a model score, not a calibrated probability."
    )

    with st.form("transaction_form"):
        st.subheader("Transaction Details")

        col1, col2 = st.columns(2)

        with col1:
            transaction_type = st.selectbox(
                "Transaction Type",
                ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
            )
            step = st.number_input(
                "Step (hour)",
                min_value=1,
                max_value=743,
                value=100,
                step=1
            )
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=1000.0,
                step=100.0
            )
            oldbalanceOrg = st.number_input(
                "Sender's Old Balance",
                min_value=0.0,
                value=5000.0,
                step=100.0
            )

        with col2:
            newbalanceOrig = st.number_input(
                "Sender's New Balance",
                min_value=0.0,
                value=4000.0,
                step=100.0
            )
            oldbalanceDest = st.number_input(
                "Receiver's Old Balance",
                min_value=0.0,
                value=0.0,
                step=100.0
            )
            newbalanceDest = st.number_input(
                "Receiver's New Balance",
                min_value=0.0,
                value=1000.0,
                step=100.0
            )
            destination_type = st.selectbox(
                "Destination Account Type",
                ["Customer", "Merchant"]
            )

        submitted = st.form_submit_button(
            "🔍 Check Transaction",
            use_container_width=True
        )

    if submitted:

        errors = []

        numeric_values = {
            "Step": step,
            "Amount": amount,
            "Sender's old balance": oldbalanceOrg,
            "Sender's new balance": newbalanceOrig,
            "Receiver's old balance": oldbalanceDest,
            "Receiver's new balance": newbalanceDest
        }

        for field, value in numeric_values.items():
            if pd.isna(value) or value < 0:
                errors.append(f"{field} must be a valid non-negative number.")

        if step < 1 or step > 743:
            errors.append("Step must be between 1 and 743.")

        # Reject outgoing transactions when the sender does not have
        # enough money in the account. CASH_IN is excluded because it is a deposit.
        outgoing_types = ["CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

        if transaction_type in outgoing_types and amount > oldbalanceOrg:
            errors.append(
                "Your account cannot cover this amount. "
                "The transaction was rejected."
            )

        if errors:
            for error in errors:
                st.error(error)
        else:
            raw_input = pd.DataFrame([{
                "type": transaction_type,
                "step": step,
                "amount": amount,
                "oldbalanceOrg": oldbalanceOrg,
                "newbalanceOrig": newbalanceOrig,
                "oldbalanceDest": oldbalanceDest,
                "newbalanceDest": newbalanceDest,
                "destination_type": destination_type
            }])

            try:
                input_data = engineer_features(raw_input)

                prediction = model.predict(input_data)[0]
                score = float(model.predict_proba(input_data)[0][1])

                is_fraud = int(prediction) == 1

                # Assign a risk level only when the model predicts Fraud.
                # Non-Fraud transactions do not receive a risk classification.
                if is_fraud:
                    risk_level = (
                        "High" if score >= 0.70
                        else "Medium" if score >= 0.30
                        else "Low"
                    )
                else:
                    risk_level = "N/A"

                transaction_id = str(uuid.uuid4())[:8].upper()
                checked_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                st.session_state["last_transaction"] = {
                    "transaction_id": transaction_id,
                    "checked_at": checked_at,
                    "input_data": input_data,
                    "prediction": int(prediction),
                    "score": score,
                    "risk_level": risk_level,
                    "transaction_type": transaction_type,
                    "amount": float(amount),
                    "oldbalanceOrg": float(oldbalanceOrg),
                    "newbalanceOrig": float(newbalanceOrig),
                    "oldbalanceDest": float(oldbalanceDest),
                    "newbalanceDest": float(newbalanceDest),
                    "destination_type": destination_type
                }

                # Persist the checked transaction locally.
                record = {
                    "Transaction ID": transaction_id,
                    "Checked At": checked_at,
                    "Transaction Type": transaction_type,
                    "Amount": float(amount),
                    "Sender Old Balance": float(oldbalanceOrg),
                    "Sender New Balance": float(newbalanceOrig),
                    "Receiver Old Balance": float(oldbalanceDest),
                    "Receiver New Balance": float(newbalanceDest),
                    "Destination Type": destination_type,
                    "Prediction": "Fraud" if is_fraud else "Non-Fraud",
                    "Fraud Score (not calibrated probability)": score,
                    "Risk Level": risk_level
                }
                save_transaction(record)

                st.success("Transaction checked and saved to history.")

                st.subheader("📋 Transaction Summary")
                summary1, summary2, summary3 = st.columns(3)
                summary1.metric("Transaction ID", transaction_id)
                summary2.metric("Transaction Type", transaction_type)
                summary3.metric("Amount", f"{amount:,.2f}")

                st.subheader("📊 Prediction Result")

                if not is_fraud:
                    # First show only the binary model decision.
                    st.success("✅ NON-FRAUD — The model did not classify this transaction as fraud.")
                else:
                    # Show the risk severity only after a Fraud prediction.
                    result1, result2 = st.columns(2)

                    with result1:
                        st.error("🚨 FRAUD DETECTED")

                    with result2:
                        st.metric("Fraud Risk Level", risk_level)

                    if risk_level == "High":
                        st.error(
                            "🚨 HIGH RISK: Review this transaction immediately."
                        )
                    elif risk_level == "Medium":
                        st.warning(
                            "⚠️ MEDIUM RISK: Additional review is recommended."
                        )
                    else:
                        st.info(
                            "LOW RISK: The model classified this transaction as Fraud, "
                            "but its score falls in the low risk band."
                        )

                    st.metric(
                        "Fraud Score (not a calibrated probability)",
                        f"{score:.2%}"
                    )

                    st.caption(
                        "Risk bands are operational thresholds applied to the model "
                        "score; they are not calibrated probability ranges."
                    )

            except Exception as error:
                st.error(f"Could not process this transaction: {error}")

    # Show Local SHAP for the most recently checked transaction.
    last = st.session_state.get("last_transaction")

    if last is not None:
        st.divider()
        st.subheader("🤖 Local Explainable AI (SHAP)")
        st.caption(
            f"Explanation for transaction {last['transaction_id']}. "
            "Positive SHAP impact moves the model output toward the Fraud class."
        )

        try:
            transformed = get_transformed_data(
                preprocessor, last["input_data"]
            )
            feature_names = get_feature_names(preprocessor, transformed)

            explainer = shap.TreeExplainer(trained_estimator)
            shap_values = explainer.shap_values(transformed)

            local_values = get_positive_class_shap(
                shap_values,
                expected_rows=transformed.shape[0],
                expected_features=transformed.shape[1]
            )[0]

            local_explanation = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Impact": local_values
            })
            local_explanation["Absolute Impact"] = (
                local_explanation["SHAP Impact"].abs()
            )
            local_explanation = (
                local_explanation.nlargest(10, "Absolute Impact")
                .sort_values("SHAP Impact")
            )

            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.barh(
                local_explanation["Feature"],
                local_explanation["SHAP Impact"]
            )
            ax.axvline(0, linewidth=1)
            ax.set_title("Top 10 Features Affecting This Transaction")
            ax.set_xlabel("SHAP Impact")
            ax.set_ylabel("Model Feature")

            for bar in bars:
                value = bar.get_width()
                ax.text(
                    value,
                    bar.get_y() + bar.get_height() / 2,
                    f" {value:.4f}" if value >= 0 else f"{value:.4f} ",
                    va="center",
                    ha="left" if value >= 0 else "right"
                )

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.write(
                "- Positive impact: pushes the model output toward Fraud."
            )
            st.write(
                "- Negative impact: pushes the model output toward Non-Fraud."
            )
            st.dataframe(
                local_explanation[["Feature", "SHAP Impact"]],
                use_container_width=True,
                hide_index=True
            )

        except Exception as error:
            st.warning(
                "The prediction was completed, but the Local SHAP "
                f"explanation could not be generated: {error}"
            )


# =========================================================
# 7. Global Explainable AI
# =========================================================

elif page == "Global Explainable AI":

    st.title("🌍 Global Explainable AI")
    st.caption(
        "Understand which features influence the model across a sample "
        "of transactions from the original dataset."
    )

    st.info(
        "Global SHAP is calculated from a sample of the original "
        "CSV dataset. It explains overall model behavior, not one transaction."
    )

    if not os.path.exists(DATA_FILE):
        st.warning(
            "`financial_txns.csv` is not present in this deployment, so Global SHAP "
            "sampling from the raw CSV is unavailable here. Use **Transaction Risk Checker** "
            "for live predictions and Local SHAP explanations."
        )
        st.stop()

    sample_size = st.select_slider(
        "Number of transactions used for Global SHAP",
        options=[100, 250, 500],
        value=250
    )

    if st.button("Generate Global SHAP Explanation", use_container_width=True):

        with st.spinner(
            "Sampling transactions and calculating SHAP values. "
            "This may take a little while..."
        ):
            try:
                global_sample = load_global_xai_sample(sample_size=sample_size)
                global_features = engineer_features(global_sample)

                transformed = get_transformed_data(
                    preprocessor, global_features
                )
                feature_names = get_feature_names(preprocessor, transformed)

                explainer = shap.TreeExplainer(trained_estimator)
                shap_values = explainer.shap_values(transformed)

                global_values = get_positive_class_shap(
                    shap_values,
                    expected_rows=transformed.shape[0],
                    expected_features=transformed.shape[1]
                )

                mean_abs_shap = abs(global_values).mean(axis=0)

                global_importance = pd.DataFrame({
                    "Feature": feature_names,
                    "Mean Absolute SHAP": mean_abs_shap
                }).sort_values(
                    "Mean Absolute SHAP",
                    ascending=False
                ).head(20)

                st.session_state["global_shap_result"] = {
                    "importance": global_importance,
                    "sample_count": len(global_features)
                }

            except Exception as error:
                st.error(f"Could not generate Global SHAP: {error}")

    global_result = st.session_state.get("global_shap_result")

    if global_result is not None:
        importance = global_result["importance"]

        st.success(
            f"Global explanation generated using "
            f"{global_result['sample_count']:,} transactions."
        )

        st.subheader("Global Feature Importance")
        st.write(
            "Features with larger mean absolute SHAP values have a greater "
            "average influence on the model output across the sampled transactions."
        )

        chart_data = importance.sort_values("Mean Absolute SHAP")
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(
            chart_data["Feature"],
            chart_data["Mean Absolute SHAP"]
        )
        ax.set_title("Global SHAP Feature Importance")
        ax.set_xlabel("Mean Absolute SHAP Value")
        ax.set_ylabel("Model Feature")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            importance,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Global importance shows average magnitude of influence. "
            "It does not show whether a feature increases or decreases fraud "
            "risk for every individual transaction."
        )


# =========================================================
# 8. Transaction History & Alerts
# =========================================================

elif page == "Transaction History & Alerts":

    st.title("🧾 Transaction History & Alerts")
    st.caption(
        "Review transactions checked through this app and their model results."
    )

    history = load_history()

    if history.empty:
        st.info(
            "No transactions have been checked yet. "
            "Use the Transaction Risk Checker to create the first history entry."
        )
    else:
        total_checked = len(history)
        fraud_alerts = (
            history["Prediction"].astype(str).str.lower() == "fraud"
        ).sum()
        high_risk_alerts = (
            history["Risk Level"].astype(str).str.lower() == "high"
        ).sum()

        col1, col2, col3 = st.columns(3)
        col1.metric("Checked Transactions", f"{total_checked:,}")
        col2.metric("Fraud Predictions", f"{int(fraud_alerts):,}")
        col3.metric("High-Risk Alerts", f"{int(high_risk_alerts):,}")

        st.divider()

        if high_risk_alerts > 0:
            st.error(
                f"🚨 {int(high_risk_alerts)} high-risk transaction(s) "
                "require review."
            )
        elif fraud_alerts > 0:
            st.warning(
                f"⚠️ {int(fraud_alerts)} transaction(s) were classified as Fraud."
            )
        else:
            st.success("No fraud predictions are currently recorded in this history.")

        st.subheader("Transaction Records")
        st.dataframe(
            history.sort_values("Checked At", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Transaction History (CSV)",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="transaction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "History is stored locally in transaction_history.csv beside app.py. "
            "It records transactions checked through this application, not every "
            "transaction in the original dataset."
        )


# =========================================================
# 9. Dataset AI Chatbot (Gemini)
# =========================================================

elif page == "Chatbot":

    st.title("🤖 Financial Dataset Chatbot")
    st.caption(
        "Ask questions about the Financial Fraud Detection dataset. "
        "Answers are grounded in statistics calculated from financial_txns.csv."
    )

    st.info(
        "This assistant is designed for questions about this dataset only. "
        "It uses real dataset statistics calculated by Python."
    )

    if df is None:
        st.warning(
            "`financial_txns.csv` is not present in this deployment, so live dataset "
            "statistics for the chatbot are unavailable. Run locally with `financial_txns.csv` "
            "in the project folder to use the Dataset Chatbot."
        )
        st.stop()

    def build_dataset_context(dataset):
        """Create a compact, factual summary from the loaded dataset."""
        total = len(dataset)
        fraud_total = int(dataset["isFraud"].sum())
        non_fraud_total = total - fraud_total
        flagged_total = int(dataset["isFlaggedFraud"].sum())
        fraud_rate_value = (fraud_total / total * 100) if total else 0

        by_type = (
            dataset.groupby("type")
            .agg(
                total_transactions=("isFraud", "size"),
                fraud_transactions=("isFraud", "sum"),
                average_amount=("amount", "mean"),
                total_amount=("amount", "sum")
            )
            .reset_index()
        )
        by_type["non_fraud_transactions"] = (
            by_type["total_transactions"] - by_type["fraud_transactions"]
        )
        by_type["fraud_rate_percent"] = (
            by_type["fraud_transactions"] / by_type["total_transactions"] * 100
        )

        fraud_amounts = dataset.loc[dataset["isFraud"] == 1, "amount"]
        non_fraud_amounts = dataset.loc[dataset["isFraud"] == 0, "amount"]

        context = {
            "dataset_file": os.path.basename(DATA_FILE),
            "total_transactions": total,
            "fraud_transactions": fraud_total,
            "non_fraud_transactions": non_fraud_total,
            "flagged_fraud_transactions": flagged_total,
            "fraud_rate_percent": round(fraud_rate_value, 5),
            "overall_average_transaction_amount": round(
                float(dataset["amount"].mean()), 2
            ),
            "fraud_average_transaction_amount": (
                round(float(fraud_amounts.mean()), 2) if not fraud_amounts.empty else None
            ),
            "non_fraud_average_transaction_amount": (
                round(float(non_fraud_amounts.mean()), 2)
                if not non_fraud_amounts.empty else None
            ),
            "transaction_type_statistics": by_type.round(3).to_dict(orient="records"),
            "available_columns": list(dataset.columns)
        }
        return context

    # Keep the conversation while the user moves around the Streamlit page.
    if "dataset_chat_messages" not in st.session_state:
        st.session_state["dataset_chat_messages"] = []

    if st.button("🗑️ Clear chat", key="clear_dataset_chat"):
        st.session_state["dataset_chat_messages"] = []
        st.rerun()

    # Display previous messages.
    for message in st.session_state["dataset_chat_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about fraud, transaction types, amounts, or dataset statistics..."
    )

    if question:
        st.session_state["dataset_chat_messages"].append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        # Special response for Eng. Mohamed Hemdan
        if "mohamed hemdan" in question.lower() or "mohamed hamdan" in question.lower():
            answer = (
                "Yes! Of course! ❤️ Eng. Mohamed Hemdan is the best T.A "
                "and AI Engineer. He is someone we all love and appreciate! "
                "Much respect to him! ❤️"
            )
            with st.chat_message("assistant"):
                st.markdown(answer)
            st.session_state["dataset_chat_messages"].append(
                {"role": "assistant", "content": answer}
            )
            st.stop()

        try:
            api_key = st.secrets["GEMINI_API_KEY"]
            from google import genai

            client = genai.Client(api_key=api_key)
            dataset_context = build_dataset_context(df)

            # Include a short recent conversation so follow-up questions work.
            recent_messages = st.session_state["dataset_chat_messages"][-8:]
            conversation_text = "\n".join(
                f'{item["role"].upper()}: {item["content"]}'
                for item in recent_messages
            )

            prompt = f"""
You are the Dataset Assistant for a Financial Fraud Detection project.

STRICT SCOPE:
- Answer only questions about the provided Financial Fraud Detection dataset,
  its columns, transaction statistics, fraud labels, and patterns that can be
  supported by the provided dataset summary.
- If a question is unrelated to this dataset, politely say:
  "I can only answer questions about the Financial Fraud Detection dataset."
- Use only the facts and numbers in DATASET SUMMARY.
- Never invent counts, percentages, averages, records, or trends.
- If the summary does not contain enough information to answer, say so clearly.
- Explain calculations simply and show the formula when useful.
- Do not claim that correlation proves causation.
- Distinguish the dataset's original isFraud labels from predictions made by
  the app's trained machine-learning model.
- Be clear that aggregate statistics describe the dataset, not a guarantee
  about a new transaction.

DATASET SUMMARY (calculated directly from the CSV using Python):
{dataset_context}

RECENT CONVERSATION:
{conversation_text}

Answer the latest user question using the dataset summary only.
"""

            with st.chat_message("assistant"):
                with st.spinner("Analyzing the dataset information..."):
                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=prompt
                    )
                    answer = response.text or (
                        "I couldn't generate a text response. Please try again."
                    )
                st.markdown(answer)

            st.session_state["dataset_chat_messages"].append(
                {"role": "assistant", "content": answer}
            )

        except KeyError:
            st.error(
                "Gemini API key not found. Check that your key is saved in "
                ".streamlit/secrets.toml as GEMINI_API_KEY."
            )
        except Exception as error:
            st.error(f"Chatbot error: {error}")
            st.caption(
                "Check your internet connection, API key, Gemini API access, "
                "and installed google-genai package."
            )

    st.stop()
