from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SMS Spam Detection Dashboard",
    page_icon="📱",
    layout="wide"
)

# ---------------- LOAD DATA ----------------
data = pd.read_csv("spam.csv")

X = data["v2"]
y = data["v1"]

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- TFIDF ----------------
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------------- MODEL ----------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📋 MENU")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Dataset",
        "Prediction",
        "Accuracy & Charts",
        "Project Report"
    ]
)

# ===================================================
# DASHBOARD
# ===================================================
if page == "Dashboard":

    st.title("📱 SMS SPAM DETECTION SYSTEM")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total SMS",
            len(data)
        )

    with col2:
        st.metric(
            "Spam SMS",
            (data["v1"] == "spam").sum()
        )

    with col3:
        st.metric(
            "Model Accuracy",
            f"{accuracy*100:.2f}%"
        )

    st.markdown("---")

    st.info("""
    This application detects whether an SMS is
    Spam or NotSpam using Machine Learning.
    """)

# ===================================================
# DATASET
# ===================================================
elif page == "Dataset":

    st.title("📂 Dataset Information")

    st.write("Dataset Name : spam.csv")

    st.write("Total Rows :", len(data))

    st.write("Total Columns :", len(data.columns))

    st.dataframe(data.head(300))

# ===================================================
# PREDICTION
# ===================================================
elif page == "Prediction":

    st.title("📈 SMS Prediction")

    sample_sms = data["v2"].head(100).tolist()

    selected_sms = st.selectbox(
        "Select Sample SMS",
        [""] + sample_sms
    )

    message = st.text_area(
        "Enter SMS Message",
        value=selected_sms,
        height=150
    )

    if st.button("Predict SMS"):

        if message.strip() != "":

            text = message.lower()

            spam_keywords = [
                "win",
                "won",
                "lottery",
                "free",
                "prize",
                "bank",
                "cash",
                "offer",
                "click",
                "urgent",
                "reward",
                "congratulations"
            ]

            keyword_match = any(
                word in text
                for word in spam_keywords
            )

            msg_vec = vectorizer.transform([message])

            prediction = model.predict(msg_vec)[0]

            probability = max(
                model.predict_proba(msg_vec)[0]
            ) * 100

            st.subheader("Prediction Result")

            if keyword_match:
                st.error("🚨 SPAM SMS")
            elif prediction == "spam":
                st.error("🚨 SPAM SMS")
            else:
                st.success("✅ NOTSPAM SMS")

            st.info(
                f"Confidence : {probability:.2f}%"
            )

        else:
            st.warning("Please Enter SMS")

# ===================================================
# ACCURACY AND CHARTS
# ===================================================
elif page == "Accuracy & Charts":

    st.title("📊 Accuracy & Charts")

    st.success(
        f"Model Accuracy : {accuracy*100:.2f}%"
    )

    st.markdown("---")

    st.subheader("Dataset Distribution")

    counts = data["v1"].value_counts()

    fig, ax = plt.subplots(figsize=(3,3))

    ax.pie(
        counts,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.axis("equal")

    st.pyplot(fig)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total SMS",
            len(data)
        )

    with col2:
        st.metric(
            "Spam SMS",
            (data["v1"] == "spam").sum()
        )

    with col3:
        st.metric(
            "NotSpam SMS",
            (data["v1"] != "spam").sum()
        )

# ===================================================
# PROJECT REPORT
# ===================================================
elif page == "Project Report":

    st.title("📄 Project Report")

    st.header("Project Name")
    st.write(
        "SMS Spam Detection System"
    )

    st.header("Why This Project?")
    st.write("""
    SMS spam messages are increasing day by day.
    Many users receive fake lottery, prize and
    bank-related messages. This project helps
    identify Spam and NotSpam SMS automatically.
    """)

    st.header("Algorithm Used")
    st.write("""
    Multinomial Naive Bayes
    """)

    st.header("Why Naive Bayes?")
    st.write("""
    • Fast for text classification

    • Works well with SMS data

    • High accuracy

    • Easy to train and deploy
    """)

    st.header("Feature Extraction")
    st.write("""
    TF-IDF Vectorizer converts text messages
    into numeric values so the machine learning
    algorithm can understand them.
    """)

    st.header("Workflow")

    st.write("""
    1. Load Dataset

    2. Split Dataset

    3. Apply TF-IDF

    4. Train Naive Bayes Model

    5. Test Model

    6. Calculate Accuracy

    7. Predict New SMS

    8. Display Results
    """)

    st.header("Benefits")

    st.write("""
    • Detects spam SMS

    • Protects users from fraud

    • Saves time

    • Easy to use dashboard

    • Useful for real-world applications
    """)

    st.success("Project Report Completed ✅")