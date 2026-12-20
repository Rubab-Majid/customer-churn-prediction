
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction & Retention Analysis",
    page_icon="📊",
    layout="wide"
)

sns.set_theme(style="whitegrid")


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "customer-churn-cleaned.csv"
MODEL_PATH = BASE_DIR / "models" / "churn-model.pkl"


# ============================================================
# 3. LOAD DATA AND MODEL
# ============================================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    return data


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Run 04_model_training.ipynb first."
        )

    model = joblib.load(MODEL_PATH)

    return model


try:
    df = load_data()
    model = load_model()

except Exception as error:

    st.error(f"Application loading error: {error}")

    st.stop()


# ============================================================
# 4. MODEL INFORMATION
# ============================================================

classifier = model.named_steps["classifier"]

model_name = type(classifier).__name__

MODEL_DISPLAY_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "DecisionTreeClassifier": "Decision Tree",
    "RandomForestClassifier": "Random Forest"
}

selected_model_name = MODEL_DISPLAY_NAMES.get(
    model_name,
    model_name
)


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📊 Customer Churn Analysis")

st.sidebar.write(
    "Analyze customer behavior and predict potential churn."
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Churn Analysis",
        "Predict Customer Churn",
        "Model Insights"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.success(selected_model_name)

st.sidebar.caption(
    "Machine learning model loaded successfully."
)


# ============================================================
# 6. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.title("Customer Churn Prediction & Retention Analysis")

    st.write(
        "Explore customer behavior, monitor churn patterns, "
        "and identify opportunities to improve customer retention."
    )

    # Calculate business KPIs
    total_customers = len(df)

    churned_customers = (
        df["Churn"] == "Yes"
    ).sum()

    retained_customers = (
        df["Churn"] == "No"
    ).sum()

    churn_rate = (
        churned_customers / total_customers * 100
    )

    retention_rate = (
        retained_customers / total_customers * 100
    )

    average_monthly_charges = df["MonthlyCharges"].mean()

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    col4.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    st.divider()

    st.subheader("Customer Churn Distribution")

    col1, col2 = st.columns(2)

    with col1:

        churn_counts = df["Churn"].value_counts()

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.pie(
            churn_counts,
            labels=churn_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Customer Churn Distribution")

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.metric(
            "Average Monthly Charges",
            f"${average_monthly_charges:.2f}"
        )

        st.metric(
            "Average Customer Tenure",
            f"{df['tenure'].mean():.1f} months"
        )

        st.metric(
            "Average Total Charges",
            f"${df['TotalCharges'].mean():.2f}"
        )

        st.info(
            f"{churn_rate:.2f}% of customers in this dataset "
            "have churned. This is a historical dataset-level "
            "measure, not a live churn rate."
        )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# ============================================================
# 7. CHURN ANALYSIS PAGE
# ============================================================

elif page == "Churn Analysis":

    st.title("Customer Churn Analysis")

    st.write(
        "Explore how customer characteristics and service "
        "subscriptions relate to churn."
    )

    # --------------------------------------------------------
    # Churn by contract
    # --------------------------------------------------------

    st.subheader("Churn Rate by Contract Type")

    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        x=contract_churn.index,
        y=contract_churn.values,
        ax=ax
    )

    ax.set_title("Churn Rate by Contract Type")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # Churn by payment method
    # --------------------------------------------------------

    st.subheader("Churn Rate by Payment Method")

    payment_churn = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        x=payment_churn.index,
        y=payment_churn.values,
        ax=ax
    )

    ax.set_title("Churn Rate by Payment Method")
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Churn Rate (%)")

    plt.xticks(rotation=20, ha="right")

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # Churn by tenure
    # --------------------------------------------------------

    st.subheader("Customer Tenure Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=30,
        kde=True,
        ax=ax
    )

    ax.set_title("Customer Tenure by Churn Status")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # Churn by monthly charges
    # --------------------------------------------------------

    st.subheader("Monthly Charges by Churn Status")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        hue="Churn",
        legend=False,
        ax=ax
    )

    ax.set_title("Monthly Charges vs Churn")
    ax.set_xlabel("Churn Status")
    ax.set_ylabel("Monthly Charges ($)")

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # Churn by technical support
    # --------------------------------------------------------

    st.subheader("Churn Rate by Technical Support")

    support_churn = (
        df.groupby("TechSupport")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        x=support_churn.index,
        y=support_churn.values,
        ax=ax
    )

    ax.set_title("Churn Rate by Technical Support")
    ax.set_xlabel("Technical Support")
    ax.set_ylabel("Churn Rate (%)")

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    st.subheader("Business Interpretation")

    highest_contract = contract_churn.idxmax()
    highest_payment = payment_churn.idxmax()
    highest_support = support_churn.idxmax()

    st.write(
        f"- Contract category with the highest churn rate: "
        f"**{highest_contract}**."
    )

    st.write(
        f"- Payment method with the highest churn rate: "
        f"**{highest_payment}**."
    )

    st.write(
        f"- Technical support category with the highest churn rate: "
        f"**{highest_support}**."
    )

    st.caption(
        "These are associations in the historical dataset. "
        "They do not establish that these factors cause churn."
    )


# ============================================================
# 8. CUSTOMER CHURN PREDICTION PAGE
# ============================================================

elif page == "Predict Customer Churn":

    st.title("Predict Customer Churn")

    st.write(
        "Enter customer details below to estimate the likelihood "
        "that the customer will leave the company."
    )

    st.info(
        "The prediction uses the trained machine learning pipeline. "
        "For the most accurate result, provide actual customer "
        "billing and service information."
    )

    with st.form("customer_prediction_form"):

        st.subheader("Customer Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x == 1 else "No"
                )
            )

            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12,
                step=1
            )

        with col2:

            contract = st.selectbox(
                "Contract Type",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=2000.0,
                value=70.0,
                step=5.0
            )

            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=840.0,
                step=10.0,
                help=(
                    "Enter the customer's actual accumulated "
                    "charges if available. For a new customer, "
                    "enter 0."
                )
            )

        st.divider()

        st.subheader("Phone Services")

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        if phone_service == "Yes":

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No"]
            )

        else:

            multiple_lines = "No phone service"

            st.caption(
                "Multiple Lines is automatically set to "
                "'No phone service'."
            )

        st.divider()

        st.subheader("Internet Services")

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        if internet_service == "No":

            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

            st.caption(
                "Internet-related services are automatically "
                "set to 'No internet service'."
            )

        else:

            col1, col2 = st.columns(2)

            with col1:

                online_security = st.selectbox(
                    "Online Security",
                    ["Yes", "No"]
                )

                online_backup = st.selectbox(
                    "Online Backup",
                    ["Yes", "No"]
                )

                device_protection = st.selectbox(
                    "Device Protection",
                    ["Yes", "No"]
                )

            with col2:

                tech_support = st.selectbox(
                    "Tech Support",
                    ["Yes", "No"]
                )

                streaming_tv = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No"]
                )

                streaming_movies = st.selectbox(
                    "Streaming Movies",
                    ["Yes", "No"]
                )

        st.divider()

        threshold = st.slider(
            "Churn Classification Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help=(
                "A lower threshold identifies more customers "
                "as potential churners, usually increasing recall "
                "but also potentially increasing false positives."
            )
        )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        # Create input data in the same feature structure
        # used during model training.

        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        try:

            # Predict probability of churn
            churn_probability = model.predict_proba(
                customer_data
            )[0][1]

            # Apply selected threshold
            prediction = int(
                churn_probability >= threshold
            )

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Estimated Churn Probability",
                    f"{churn_probability * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Classification Threshold",
                    f"{threshold * 100:.0f}%"
                )

            st.progress(
                float(churn_probability)
            )

            if prediction == 1:

                st.error(
                    "Potential Churn: This customer is classified "
                    "as likely to churn at the selected threshold."
                )

                st.write(
                    "Business suggestion: Review the customer's "
                    "service experience, billing concerns, and "
                    "available retention options."
                )

            else:

                st.success(
                    "Customer Retained: This customer is classified "
                    "as unlikely to churn at the selected threshold."
                )

            st.caption(
                "The probability is a model estimate, not a guarantee "
                "of future customer behavior. Changing the threshold "
                "changes the classification, not the underlying "
                "probability."
            )

            with st.expander("View submitted customer information"):

                st.dataframe(
                    customer_data,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Prediction could not be generated: {error}"
            )


# ============================================================
# 9. MODEL INSIGHTS PAGE
# ============================================================

elif page == "Model Insights":

    st.title("Machine Learning Model Insights")

    st.write(
        "Understand which algorithm is being used and "
        "which customer features are most influential "
        "in its predictions."
    )

    st.subheader("Selected Machine Learning Algorithm")

    st.success(selected_model_name)

    st.write(
        f"The application is currently using "
        f"**{selected_model_name}**."
    )

    st.caption(
        "This algorithm was selected through cross-validation "
        "in the model training notebook."
    )

    st.divider()

    st.subheader("Feature Importance")

    try:

        preprocessor = model.named_steps["preprocessor"]

        feature_names = preprocessor.get_feature_names_out()

        if hasattr(classifier, "feature_importances_"):

            importance_values = classifier.feature_importances_

            importance_label = "Tree Feature Importance"

        elif hasattr(classifier, "coef_"):

            importance_values = np.abs(classifier.coef_[0])

            importance_label = (
                "Absolute Logistic Regression Coefficient"
            )

        else:

            st.warning(
                "Feature importance is not available "
                "for the selected classifier."
            )

            importance_values = None

        if importance_values is not None:

            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance_values
            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False
            ).head(15)

            fig, ax = plt.subplots(figsize=(10, 7))

            sns.barplot(
                data=importance_df.sort_values(
                    by="Importance",
                    ascending=True
                ),
                x="Importance",
                y="Feature",
                ax=ax
            )

            ax.set_title("Top 15 Model Features")
            ax.set_xlabel(importance_label)
            ax.set_ylabel("Feature")

            st.pyplot(fig)

            plt.close(fig)

            st.dataframe(
                importance_df,
                use_container_width=True
            )

    except Exception as error:

        st.warning(
            f"Feature importance could not be displayed: {error}"
        )

    st.divider()

    st.subheader("Model Limitations")

    st.write(
        """
        - Predictions depend on the quality and representativeness
          of the training dataset.
        - Historical relationships may not remain the same
          in future customer populations.
        - Predicted probabilities are estimates, not guarantees.
        - Classification thresholds influence the balance
          between identifying churners and avoiding false alarms.
        - Feature importance indicates model association,
          not causation.
        """
    )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.caption(
    "Customer Churn Prediction & Retention Analysis"
)