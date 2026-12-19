import io

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Booking Cancellation Predictor",
    page_icon="■",
    layout="wide",
)

RANDOM_STATE = 42


# ---------------------------------------------------------
# DATASET AND MODEL TRAINING
# ---------------------------------------------------------
@st.cache_resource
def train_models():
    np.random.seed(RANDOM_STATE)
    n = 3000

    df = pd.DataFrame({
        "lead_time": np.random.randint(0, 366, n),
        "avg_price": np.round(np.random.uniform(50, 350, n), 2),
        "special_requests": np.random.randint(0, 5, n),
        "previous_cancellations": np.random.poisson(0.25, n),
        "booking_changes": np.random.poisson(0.5, n),
        "weekend_nights": np.random.randint(0, 5, n),
        "weekday_nights": np.random.randint(1, 8, n),
        "adults": np.random.randint(1, 5, n),
        "deposit_type": np.random.choice(
            ["No Deposit", "Non Refund", "Refundable"],
            n,
            p=[0.78, 0.15, 0.07],
        ),
        "customer_type": np.random.choice(
            ["Transient", "Contract", "Group"],
            n,
            p=[0.75, 0.15, 0.10],
        ),
        "market_segment": np.random.choice(
            ["Online", "Offline", "Corporate", "Direct"],
            n,
            p=[0.48, 0.22, 0.15, 0.15],
        ),
    })

    logit = (
        -2.0
        + 0.008 * df["lead_time"]
        + 0.75 * (df["deposit_type"] == "Non Refund").astype(int)
        - 0.35 * (df["deposit_type"] == "Refundable").astype(int)
        + 0.55 * df["previous_cancellations"]
        - 0.28 * df["special_requests"]
        + 0.30 * (df["market_segment"] == "Online").astype(int)
        - 0.25 * (df["customer_type"] == "Contract").astype(int)
    )

    probability = 1 / (1 + np.exp(-logit))
    df["is_canceled"] = np.random.binomial(1, probability)

    X = df.drop("is_canceled", axis=1)
    y = df["is_canceled"]

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features),
    ])

    knn_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier(n_neighbors=7)),
    ])
    knn_model.fit(X_train, y_train)
    knn_predictions = knn_model.predict(X_test)

    tree_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=10,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        )),
    ])
    tree_model.fit(X_train, y_train)
    tree_predictions = tree_model.predict(X_test)

    def evaluate_model(name, model, predictions):
        probabilities = model.predict_proba(X_test)[:, 1]
        return {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1-score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        }

    results = pd.DataFrame([
        evaluate_model("k-NN", knn_model, knn_predictions),
        evaluate_model("Decision Tree", tree_model, tree_predictions),
    ])

    return (
        df,
        X_test,
        y_test,
        knn_model,
        tree_model,
        knn_predictions,
        tree_predictions,
        results,
    )


# ---------------------------------------------------------
# APP HEADER
# ---------------------------------------------------------
st.title("■ Booking Cancellation Predictor")
st.caption("AI / Machine Learning Project — Group 12")
st.write(
    "This application compares two classification models — "
    "**K-Nearest Neighbours (k-NN)** and **Decision Tree** — "
    "and predicts whether a hotel booking may be cancelled."
)

with st.spinner("Generating demonstration dataset and training models..."):
    (
        df,
        X_test,
        y_test,
        knn_model,
        tree_model,
        knn_predictions,
        tree_predictions,
        results,
    ) = train_models()

st.info(
    "Demo note: The notebook creates a synthetic dataset of 3,000 bookings. "
    "The displayed model results are for demonstration and are not trained "
    "on real hotel records."
)


# ---------------------------------------------------------
# SIDEBAR INPUTS
# ---------------------------------------------------------
st.sidebar.header("Enter Booking Details")

lead_time = st.sidebar.slider("Lead time (days)", 0, 365, 120)
avg_price = st.sidebar.number_input(
    "Average price per day", 50.0, 350.0, 180.0, 5.0
)
special_requests = st.sidebar.slider("Special requests", 0, 4, 1)
previous_cancellations = st.sidebar.number_input(
    "Previous cancellations", 0, 10, 0
)
booking_changes = st.sidebar.number_input("Booking changes", 0, 10, 0)
weekend_nights = st.sidebar.slider("Weekend nights", 0, 4, 1)
weekday_nights = st.sidebar.slider("Weekday nights", 1, 7, 3)
adults = st.sidebar.slider("Number of adults", 1, 4, 2)
deposit_type = st.sidebar.selectbox(
    "Deposit type", ["No Deposit", "Non Refund", "Refundable"]
)
customer_type = st.sidebar.selectbox(
    "Customer type", ["Transient", "Contract", "Group"]
)
market_segment = st.sidebar.selectbox(
    "Market segment", ["Online", "Offline", "Corporate", "Direct"]
)
model_choice = st.sidebar.selectbox(
    "Prediction model", ["Decision Tree", "k-NN"]
)

new_booking = pd.DataFrame([{
    "lead_time": lead_time,
    "avg_price": avg_price,
    "special_requests": special_requests,
    "previous_cancellations": previous_cancellations,
    "booking_changes": booking_changes,
    "weekend_nights": weekend_nights,
    "weekday_nights": weekday_nights,
    "adults": adults,
    "deposit_type": deposit_type,
    "customer_type": customer_type,
    "market_segment": market_segment,
}])


# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tab_predict, tab_data, tab_models, tab_about = st.tabs([
    "■ Prediction",
    "■ Dataset",
    "■ Model Performance",
    "■■ About Project",
])


with tab_predict:
    st.subheader("Booking cancellation prediction")
    st.write("Review the booking details entered in the sidebar.")

    chosen_model = (
        tree_model if model_choice == "Decision Tree" else knn_model
    )
    prediction = int(chosen_model.predict(new_booking)[0])
    cancel_probability = float(
        chosen_model.predict_proba(new_booking)[0][1]
    )

    left, right = st.columns(2)

    with left:
        st.markdown("**Prediction result**")
        if prediction == 1:
            st.error("Booking may be cancelled")
        else:
            st.success("Booking may not be cancelled")

    with right:
        st.metric(
            "Estimated cancellation probability",
            f"{cancel_probability:.1%}",
        )
        st.progress(cancel_probability)

    st.markdown("**Booking details**")
    st.dataframe(
        new_booking,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "This is a model estimate for educational demonstration, "
        "not a guaranteed outcome."
    )


with tab_data:
    st.subheader("Sample dataset overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total bookings", f"{len(df):,}")
    c2.metric("Cancelled bookings", f"{int(df['is_canceled'].sum()):,}")
    c3.metric("Cancellation rate", f"{df['is_canceled'].mean():.1%}")

    st.markdown("**Preview of dataset**")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    st.markdown("**Dataset summary**")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x="is_canceled", ax=ax)
    ax.set_title("Booking Cancellation Distribution")
    ax.set_xlabel("0 = Not Cancelled, 1 = Cancelled")
    ax.set_ylabel("Number of bookings")
    st.pyplot(fig)
    plt.close(fig)


with tab_models:
    st.subheader("Model comparison")
    st.dataframe(
        results.round(3),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Confusion matrices**")
    col1, col2 = st.columns(2)

    for col, name, predictions in [
        (col1, "k-NN", knn_predictions),
        (col2, "Decision Tree", tree_predictions),
    ]:
        cm = confusion_matrix(y_test, predictions)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        col.pyplot(fig)
        plt.close(fig)

    st.markdown("**Classification report**")
    report_model = st.selectbox(
        "Choose model report", ["Decision Tree", "k-NN"]
    )
    report_predictions = (
        tree_predictions if report_model == "Decision Tree"
        else knn_predictions
    )
    st.code(
        classification_report(
            y_test, report_predictions, zero_division=0
        )
    )

    st.markdown("**Decision Tree visualization (first three levels)**")
    fitted_preprocessor = tree_model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    fitted_tree = tree_model.named_steps["classifier"]

    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(
        fitted_tree,
        feature_names=feature_names,
        class_names=["Not Cancelled", "Cancelled"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("Decision Tree (first three levels shown)")
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "■■ Download model comparison CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="booking_model_comparison.csv",
        mime="text/csv",
    )


with tab_about:
    st.subheader("Project workflow")
    st.markdown("""
1. Generate a synthetic hotel-booking dataset.
2. Separate input features and the target column (`is_canceled`).
3. Split the data into 80% training and 20% testing sets.
4. Fill missing values, scale numeric columns and one-hot encode categorical columns.
5. Train a k-NN model and a Decision Tree model.
6. Evaluate both models using Accuracy, Precision, Recall, F1-score and ROC-AUC.
7. Use the selected model to estimate the cancellation probability of a new booking.
""")

    st.markdown("**Input features used**")
    st.write(", ".join(df.drop(columns=["is_canceled"]).columns.tolist()))

    st.markdown("**Save trained models**")
    model_files = {
        "booking_cancellation_decision_tree.pkl": tree_model,
        "booking_cancellation_knn.pkl": knn_model,
    }

    for filename, model in model_files.items():
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        st.download_button(
            f"■■ Download {filename}",
            data=buffer.getvalue(),
            file_name=filename,
            mime="application/octet-stream",
            key=filename,
        )


st.divider()
st.caption("Booking Cancellation Predictor | AI/ML Project — Group 12")
