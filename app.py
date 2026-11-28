
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MailGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. MODEL LOADING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "enron_best_pipeline.pkl"


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# ==========================================
# 3. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# 4. CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>

/* Main Application Background */

.stApp {
    background-color: #0b1120 !important;
    color: #e5e7eb;
}


/* Streamlit Header Background */

[data-testid="stHeader"] {
    background-color: #0b1120 !important;
}


/* Streamlit Toolbar Background */

[data-testid="stToolbar"] {
    background-color: #0b1120 !important;
}


/* App Header Background */

.stAppHeader {
    background-color: #0b1120 !important;
}


/* Sidebar Background */

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263244;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}


/* Main Titles */

.main-title {
    font-size: 34px;
    font-weight: 750;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}


/* Metric Cards */

.metric-card {
    background: #172235;
    border: 1px solid #29384e;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 10px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #f8fafc;
    font-size: 28px;
    font-weight: 700;
    margin-top: 5px;
}


/* Section Titles */

.section-title {
    color: #f8fafc;
    font-size: 21px;
    font-weight: 650;
    margin-top: 20px;
    margin-bottom: 12px;
}


/* Buttons */

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 9px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
    border: none;
}


/* Text Area */

.stTextArea textarea {
    background-color: #172235;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 8px;
}


/* DataFrame */

[data-testid="stDataFrame"] {
    border: 1px solid #29384e;
    border-radius: 8px;
}


/* File Uploader */

[data-testid="stFileUploader"] {
    background-color: #172235;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def predict_email(email_text):
    """Predict whether an email is Spam or Ham."""

    prediction = model.predict([str(email_text)])[0]

    return str(prediction).strip().lower()


def save_history(email_text, prediction):
    """Save prediction in current session."""

    record = {
        "Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Email Preview": str(email_text).replace(
            "\n", " "
        )[:80],
        "Prediction": prediction.upper()
    }

    st.session_state.history.insert(0, record)


def show_metric(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_prediction(prediction):

    if prediction == "spam":

        st.error("🚨 Spam Email Detected!")

        st.write(
            "This email has been classified as Spam."
        )

    else:

        st.success(
            "✅ This email is classified as Ham."
        )

        st.write(
            "The model classified this email as Not Spam."
        )


# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("# 🛡️ MailGuard AI")

    st.caption("Intelligent Email Protection")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Single Email Scanner",
            "Bulk Email Scanner",
            "Analytics",
            "Prediction History",
            "Model Information"
        ]
    )

    st.divider()

    st.caption("Machine Learning Project")

    st.caption("TF-IDF + LinearSVC")


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">'
        'Dashboard Overview'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Welcome to your intelligent email security dashboard.'
        '</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.history

    total = len(history)

    spam_count = sum(
        item["Prediction"] == "SPAM"
        for item in history
    )

    ham_count = total - spam_count

    col1, col2, col3 = st.columns(3)

    with col1:
        show_metric("Total Predictions", total)

    with col2:
        show_metric("Spam Detected", spam_count)

    with col3:
        show_metric("Ham Detected", ham_count)

    st.markdown(
        '<div class="section-title">'
        'Quick Actions'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "📧 **Single Email Scanner**\n\n"
            "Analyze one email message at a time."
        )

    with col2:

        st.info(
            "📂 **Bulk Email Scanner**\n\n"
            "Upload a CSV file to analyze multiple emails."
        )

    st.markdown(
        '<div class="section-title">'
        'Recent Predictions'
        '</div>',
        unsafe_allow_html=True
    )

    if history:

        st.dataframe(
            pd.DataFrame(history[:5]),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No predictions yet. Start by scanning an email."
        )


# ==========================================
# 8. SINGLE EMAIL SCANNER
# ==========================================

elif page == "Single Email Scanner":

    st.markdown(
        '<div class="main-title">'
        'Single Email Scanner'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Analyze an individual email using the trained ML model.'
        '</div>',
        unsafe_allow_html=True
    )

    email_text = st.text_area(
        "Paste your email message",
        height=250,
        placeholder="Enter the email subject and message here..."
    )

    if st.button(
        "🔍 Analyze Email",
        use_container_width=True
    ):

        if not email_text.strip():

            st.warning(
                "Please enter an email message first."
            )

        else:

            with st.spinner("Analyzing email..."):

                try:

                    prediction = predict_email(email_text)

                    save_history(
                        email_text,
                        prediction
                    )

                    show_prediction(prediction)

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )


# ==========================================
# 9. BULK EMAIL SCANNER
# ==========================================

elif page == "Bulk Email Scanner":

    st.markdown(
        '<div class="main-title">'
        'Bulk Email Scanner'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload a CSV file and analyze multiple emails at once.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:

                st.warning(
                    "The uploaded CSV file is empty."
                )

            else:

                st.write("### Dataset Preview")

                st.dataframe(
                    df.head(),
                    use_container_width=True
                )

                text_columns = df.select_dtypes(
                    include=["object", "string"]
                ).columns.tolist()

                if not text_columns:

                    st.error(
                        "No text column found in this CSV file."
                    )

                else:

                    selected_column = st.selectbox(
                        "Select the email text column",
                        text_columns
                    )

                    if st.button(
                        "🚀 Analyze All Emails",
                        use_container_width=True
                    ):

                        email_series = df[
                            selected_column
                        ].fillna("")

                        email_list = (
                            email_series.astype(str).tolist()
                        )

                        valid_indices = [
                            i for i, email in enumerate(email_list)
                            if email.strip()
                        ]

                        if not valid_indices:

                            st.warning(
                                "No valid email messages found."
                            )

                        else:

                            with st.spinner(
                                "Analyzing emails..."
                            ):

                                predictions = [
                                    "Not Analyzed"
                                ] * len(email_list)

                                valid_emails = [
                                    email_list[i]
                                    for i in valid_indices
                                ]

                                valid_predictions = model.predict(
                                    valid_emails
                                )

                                for index, prediction in zip(
                                    valid_indices,
                                    valid_predictions
                                ):

                                    predictions[index] = str(
                                        prediction
                                    ).strip().upper()

                                    save_history(
                                        email_list[index],
                                        str(prediction).strip().lower()
                                    )

                                result_df = df.copy()

                                result_df["Prediction"] = predictions

                                spam_total = predictions.count("SPAM")

                                ham_total = predictions.count("HAM")

                                st.success(
                                    "Bulk analysis completed!"
                                )

                                col1, col2, col3 = st.columns(3)

                                with col1:
                                    show_metric(
                                        "Analyzed Emails",
                                        len(valid_indices)
                                    )

                                with col2:
                                    show_metric(
                                        "Spam Emails",
                                        spam_total
                                    )

                                with col3:
                                    show_metric(
                                        "Ham Emails",
                                        ham_total
                                    )

                                st.markdown(
                                    "### Prediction Results"
                                )

                                st.dataframe(
                                    result_df,
                                    use_container_width=True,
                                    hide_index=True
                                )

                                csv_data = result_df.to_csv(
                                    index=False
                                ).encode("utf-8")

                                st.download_button(
                                    label="⬇️ Download Results CSV",
                                    data=csv_data,
                                    file_name="mailguard_predictions.csv",
                                    mime="text/csv",
                                    use_container_width=True
                                )

        except Exception as error:

            st.error(
                f"Unable to process CSV: {error}"
            )


# ==========================================
# 10. ANALYTICS
# ==========================================

elif page == "Analytics":

    st.markdown(
        '<div class="main-title">'
        'Prediction Analytics'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Statistics from predictions made in this session.'
        '</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.history

    if not history:

        st.info(
            "No prediction data available. Scan some emails first."
        )

    else:

        history_df = pd.DataFrame(history)

        total = len(history_df)

        spam_count = (
            history_df["Prediction"] == "SPAM"
        ).sum()

        ham_count = (
            history_df["Prediction"] == "HAM"
        ).sum()

        col1, col2, col3 = st.columns(3)

        with col1:
            show_metric("Total Emails", total)

        with col2:
            show_metric("Spam", int(spam_count))

        with col3:
            show_metric("Ham", int(ham_count))

        st.markdown("### Spam vs Ham")

        chart_data = pd.DataFrame({
            "Category": ["Spam", "Ham"],
            "Emails": [spam_count, ham_count]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

        st.markdown(
            "### Prediction Distribution"
        )

        distribution = pd.DataFrame({
            "Prediction": ["Spam", "Ham"],
            "Count": [spam_count, ham_count]
        })

        st.dataframe(
            distribution,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 11. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.markdown(
        '<div class="main-title">'
        'Prediction History'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Review email predictions from the current session.'
        '</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download History",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "Your prediction history is currently empty."
        )


# ==========================================
# 12. MODEL INFORMATION
# ==========================================

elif page == "Model Information":

    st.markdown(
        '<div class="main-title">'
        'Model Information'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Technical details of the trained Spam Email Detection model.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Model Architecture")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Vectorization**")

        st.info("TF-IDF Vectorizer")

    with col2:

        st.markdown("**Classification Algorithm**")

        st.info(
            "Linear Support Vector Classifier (LinearSVC)"
        )

    st.markdown("### Training Dataset")

    st.write(
        "Dataset: Enron Email Dataset"
    )

    st.write(
        "Task: Binary Text Classification"
    )

    st.write(
        "Classes: Spam and Ham"
    )

    st.markdown("### Evaluation Metrics")

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Score": [
            "99.02%",
            "98.52%",
            "99.44%",
            "98.98%"
        ]
    })

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are the previously reported held-out test-set "
        "results for this project. They are not live "
        "performance measurements."
    )

    st.markdown("### Model File")

    st.code(
        "models/enron_best_pipeline.pkl",
        language="text"
    )

    st.success(
        "Trained Pipeline loaded successfully."
    )
