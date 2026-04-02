
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc)

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Dark theme styling ─────────────────────────────────────────
st.markdown("""
    <style>
        .main { background-color: #0e1117; color: white; }
        .metric-card {
            background-color: #1e2130;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }
        h1, h2, h3 { color: #00d4ff; }
        .stSelectbox label { color: white; }
        .stSlider label { color: white; }
        .stNumberInput label { color: white; }
    </style>
""", unsafe_allow_html=True)

# ── Load models and data ───────────────────────────────────────
@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load('logreg_model.pkl'),
        "Random Forest": joblib.load('rf_model.pkl'),
        "XGBoost": joblib.load('xgb_model.pkl')
    }

@st.cache_data
def load_data():
    X_test = pd.read_csv('X_test.csv')
    y_test = pd.read_csv('y_test.csv').squeeze()
    return X_test, y_test

models = load_models()
X_test, y_test = load_data()

# ── Sidebar ────────────────────────────────────────────────────
st.sidebar.title("📊 Churn Dashboard")
st.sidebar.markdown("---")

selected_model_name = st.sidebar.selectbox(
    "🤖 Select Model",
    ["Logistic Regression", "Random Forest", "XGBoost"]
)
model = models[selected_model_name]

page = st.sidebar.radio(
    "Navigate",
    ["Model Performance", "Model Comparison", "Data Visualizations", "Predict Customer Churn"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("Built with ❤️ using Streamlit")

# ── Predictions for selected model ────────────────────────────
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ══════════════════════════════════════════════════════════════
# PAGE 1 — Model Performance
# ══════════════════════════════════════════════════════════════
if page == "Model Performance":
    st.title(f"📈 {selected_model_name} — Performance Metrics")

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    # Top metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Churn Precision", f"{report['1']['precision'] * 100:.2f}%")
    col3.metric("Churn Recall", f"{report['1']['recall'] * 100:.2f}%")
    col4.metric("Churn F1 Score", f"{report['1']['f1-score'] * 100:.2f}%")
    col5.metric("ROC AUC", f"{roc_auc:.2f}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    # Confusion Matrix
    with col1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1e2130')
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Churn', 'Churn'],
                    yticklabels=['No Churn', 'Churn'], ax=ax)
        ax.set_ylabel('Actual', color='white')
        ax.set_xlabel('Predicted', color='white')
        ax.tick_params(colors='white')
        st.pyplot(fig)

    # ROC Curve
    with col2:
        st.subheader("ROC Curve")
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1e2130')
        ax.plot(fpr, tpr, color='#00d4ff', lw=2, label=f'AUC = {roc_auc:.2f}')
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
        ax.set_xlabel('False Positive Rate', color='white')
        ax.set_ylabel('True Positive Rate', color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#1e2130', labelcolor='white')
        st.pyplot(fig)

    # Classification Report
    st.subheader("Classification Report")
    report_df = pd.DataFrame(report).transpose().round(2)
    st.dataframe(report_df.style.background_gradient(cmap='Blues'), use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE 2 — Model Comparison
# ══════════════════════════════════════════════════════════════
elif page == "Model Comparison":
    st.title("🏆 Model Comparison")
    st.markdown("Compare all 3 models side by side")

    # Compute metrics for all models
    results = {}
    for name, m in models.items():
        preds = m.predict(X_test)
        probs = m.predict_proba(X_test)[:, 1]
        report = classification_report(y_test, preds, output_dict=True)
        fpr, tpr, _ = roc_curve(y_test, probs)
        results[name] = {
            'accuracy': accuracy_score(y_test, preds),
            'precision': report['1']['precision'],
            'recall': report['1']['recall'],
            'f1': report['1']['f1-score'],
            'auc': auc(fpr, tpr),
            'preds': preds,
            'probs': probs,
            'fpr': fpr,
            'tpr': tpr
        }

    # Summary table
    st.subheader("📊 Metrics Summary")
    summary_df = pd.DataFrame({
        name: {
            'Accuracy': f"{v['accuracy'] * 100:.2f}%",
            'Churn Precision': f"{v['precision'] * 100:.2f}%",
            'Churn Recall': f"{v['recall'] * 100:.2f}%",
            'Churn F1': f"{v['f1'] * 100:.2f}%",
            'ROC AUC': f"{v['auc']:.2f}"
        }
        for name, v in results.items()
    })
    st.dataframe(summary_df.style.background_gradient(cmap='Blues', axis=1), use_container_width=True)

    st.markdown("---")

    # Bar chart comparison
    st.subheader("📊 Accuracy Comparison")
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1e2130')
    model_names = list(results.keys())
    accuracies = [v['accuracy'] * 100 for v in results.values()]
    colors = ['#00d4ff', '#ff6b6b', '#00ff99']
    bars = ax.bar(model_names, accuracies, color=colors)
    ax.set_ylabel('Accuracy (%)', color='white')
    ax.tick_params(colors='white')
    ax.set_ylim(70, 90)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f'{acc:.2f}%', ha='center', color='white', fontweight='bold')
    st.pyplot(fig)

    st.markdown("---")

    # ROC Curves for all models
    st.subheader("ROC Curves — All Models")
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1e2130')
    colors = ['#00d4ff', '#ff6b6b', '#00ff99']
    for (name, v), color in zip(results.items(), colors):
        ax.plot(v['fpr'], v['tpr'], color=color, lw=2,
                label=f"{name} (AUC = {v['auc']:.2f})")
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
    ax.set_xlabel('False Positive Rate', color='white')
    ax.set_ylabel('True Positive Rate', color='white')
    ax.tick_params(colors='white')
    ax.legend(facecolor='#1e2130', labelcolor='white')
    st.pyplot(fig)

    st.markdown("---")

    # Confusion matrices for all models
    st.subheader("Confusion Matrices — All Models")
    cols = st.columns(3)
    for col, (name, v), color in zip(cols, results.items(), colors):
        with col:
            st.markdown(f"**{name}**")
            fig, ax = plt.subplots(figsize=(4, 3))
            fig.patch.set_facecolor('#0e1117')
            ax.set_facecolor('#1e2130')
            cm = confusion_matrix(y_test, v['preds'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['No Churn', 'Churn'],
                        yticklabels=['No Churn', 'Churn'], ax=ax)
            ax.set_ylabel('Actual', color='white')
            ax.set_xlabel('Predicted', color='white')
            ax.tick_params(colors='white')
            st.pyplot(fig)

    # Best model callout
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    st.success(f"🏆 Best Model: **{best_model[0]}** with accuracy of **{best_model[1]['accuracy'] * 100:.2f}%**")


# ══════════════════════════════════════════════════════════════
# PAGE 3 — Data Visualizations
# ══════════════════════════════════════════════════════════════
elif page == "Data Visualizations":
    st.title("📊 Data Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Distribution")
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1e2130')
        churn_counts = y_test.value_counts()
        ax.bar(['No Churn', 'Churn'], churn_counts.values, color=['#00d4ff', '#ff6b6b'])
        ax.set_ylabel('Count', color='white')
        ax.tick_params(colors='white')
        for i, v in enumerate(churn_counts.values):
            ax.text(i, v + 5, str(v), ha='center', color='white', fontweight='bold')
        st.pyplot(fig)

    with col2:
        st.subheader("Predicted Churn Probability")
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1e2130')
        ax.hist(y_prob[y_test == 0], bins=30, alpha=0.7,
                color='#00d4ff', label='No Churn')
        ax.hist(y_prob[y_test == 1], bins=30, alpha=0.7,
                color='#ff6b6b', label='Churn')
        ax.set_xlabel('Churn Probability', color='white')
        ax.set_ylabel('Count', color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#1e2130', labelcolor='white')
        st.pyplot(fig)

    st.subheader("Monthly Charges by Churn")
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1e2130')
    ax.hist(X_test.loc[y_test == 0, 'MonthlyCharges'], bins=30,
            alpha=0.7, color='#00d4ff', label='No Churn')
    ax.hist(X_test.loc[y_test == 1, 'MonthlyCharges'], bins=30,
            alpha=0.7, color='#ff6b6b', label='Churn')
    ax.set_xlabel('Monthly Charges', color='white')
    ax.set_ylabel('Count', color='white')
    ax.tick_params(colors='white')
    ax.legend(facecolor='#1e2130', labelcolor='white')
    st.pyplot(fig)

    st.subheader("Tenure by Churn")
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1e2130')
    ax.hist(X_test.loc[y_test == 0, 'tenure'], bins=30,
            alpha=0.7, color='#00d4ff', label='No Churn')
    ax.hist(X_test.loc[y_test == 1, 'tenure'], bins=30,
            alpha=0.7, color='#ff6b6b', label='Churn')
    ax.set_xlabel('Tenure (months)', color='white')
    ax.set_ylabel('Count', color='white')
    ax.tick_params(colors='white')
    ax.legend(facecolor='#1e2130', labelcolor='white')
    st.pyplot(fig)


# ══════════════════════════════════════════════════════════════
# PAGE 4 — Predict Customer Churn
# ══════════════════════════════════════════════════════════════
elif page == "Predict Customer Churn":
    st.title("🔮 Predict Customer Churn")
    st.markdown(f"Using **{selected_model_name}** — change model in the sidebar")
    st.subheader("Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox('Gender', ['Male', 'Female'])
        senior_citizen = st.selectbox('Senior Citizen', [0, 1])
        partner = st.selectbox('Partner', ['Yes', 'No'])
        dependents = st.selectbox('Dependents', ['Yes', 'No'])
        tenure = st.slider('Tenure (months)', 0, 72, 12)
        phone_service = st.selectbox('Phone Service', ['Yes', 'No'])
        multiple_lines = st.selectbox('Multiple Lines', ['Yes', 'No', 'No phone service'])
        internet_service = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
        online_security = st.selectbox('Online Security', ['Yes', 'No', 'No internet service'])
        online_backup = st.selectbox('Online Backup', ['Yes', 'No', 'No internet service'])

    with col2:
        device_protection = st.selectbox('Device Protection', ['Yes', 'No', 'No internet service'])
        tech_support = st.selectbox('Tech Support', ['Yes', 'No', 'No internet service'])
        streaming_tv = st.selectbox('Streaming TV', ['Yes', 'No', 'No internet service'])
        streaming_movies = st.selectbox('Streaming Movies', ['Yes', 'No', 'No internet service'])
        contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
        paperless_billing = st.selectbox('Paperless Billing', ['Yes', 'No'])
        payment_method = st.selectbox('Payment Method', ['Electronic check', 'Mailed check',
                                                          'Bank transfer (automatic)',
                                                          'Credit card (automatic)'])
        monthly_charges = st.number_input('Monthly Charges', 0.0, 200.0, 50.0)
        total_charges = st.number_input('Total Charges', 0.0, 10000.0, float(tenure * monthly_charges))

    if st.button('🔮 Predict Churn'):
        input_data = pd.DataFrame({
            'gender': [gender],
            'SeniorCitizen': [senior_citizen],
            'Partner': [partner],
            'Dependents': [dependents],
            'tenure': [tenure],
            'PhoneService': [phone_service],
            'MultipleLines': [multiple_lines],
            'InternetService': [internet_service],
            'OnlineSecurity': [online_security],
            'OnlineBackup': [online_backup],
            'DeviceProtection': [device_protection],
            'TechSupport': [tech_support],
            'StreamingTV': [streaming_tv],
            'StreamingMovies': [streaming_movies],
            'Contract': [contract],
            'PaperlessBilling': [paperless_billing],
            'PaymentMethod': [payment_method],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [str(total_charges)]
        })

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.markdown("---")
        if prediction == 1:
            st.error(f"⚠️ This customer is likely to CHURN — {probability * 100:.2f}% probability")
        else:
            st.success(f"✅ This customer is NOT likely to churn — {probability * 100:.2f}% probability")

        st.markdown("### Prediction Confidence")
        col1, col2, col3 = st.columns(3)
        col1.metric("Selected Model", selected_model_name)
        col2.metric("Churn Probability", f"{probability * 100:.2f}%")
        col3.metric("No Churn Probability", f"{(1 - probability) * 100:.2f}%")

        # Show prediction from all models
        st.markdown("### Predictions from All Models")
        all_cols = st.columns(3)
        for col, (name, m) in zip(all_cols, models.items()):
            pred = m.predict(input_data)[0]
            prob = m.predict_proba(input_data)[0][1]
            with col:
                if pred == 1:
                    st.error(f"**{name}**\n\n⚠️ CHURN\n\n{prob * 100:.2f}%")
                else:
                    st.success(f"**{name}**\n\n✅ NO CHURN\n\n{prob * 100:.2f}%")
