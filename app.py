import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import LabelEncoder

# ─── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Analytics System",
    page_icon="🛡️",
    layout="wide"
)

# ─── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0D0D0D; color: white; }
    .stButton>button {
        background-color: #C8860A;
        color: black;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.5rem;
    }
    .stButton>button:hover { background-color: #E8A820; }
    h1, h2, h3 { color: #E8A820; }
    .metric-card {
        background-color: #1A1A1A;
        border: 1px solid #C8860A;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ───────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None
if "step" not in st.session_state:
    st.session_state.step = "upload"

# ═════════════════════════════════════════════════════════════
# STEP 1 — UPLOAD
# ═════════════════════════════════════════════════════════════
def step_upload():
    st.title("🛡️ Insurance Claim Risk & Analytics System")
    st.markdown("### Step 1: Upload Your Dataset")

    uploaded = st.file_uploader(
        "Upload insurance_claim_dataset.csv",
        type=["csv"]
    )

    if uploaded:
        df = pd.read_csv(uploaded)
        st.session_state.df = df
        st.success(f"✅ File uploaded! {df.shape[0]} rows, {df.shape[1]} columns")
        st.dataframe(df.head(10))

        col1, col2 = st.columns(2)
        with col1:
            if st.button("➕ Add a New Customer Row"):
                st.session_state.step = "add_row"
                st.rerun()
        with col2:
            if st.button("🧹 Clean the File"):
                st.session_state.step = "clean"
                st.rerun()

# ═════════════════════════════════════════════════════════════
# STEP 2 — ADD ROW
# ═════════════════════════════════════════════════════════════
def step_add_row():
    st.title("➕ Add New Customer")
    st.markdown("Fill in the details of the new customer:")

    with st.form("add_row_form"):
        col1, col2 = st.columns(2)
        with col1:
            age       = st.number_input("Customer Age", 18, 100, 30)
            income    = st.number_input("Annual Income (₹)", 100000, 5000000, 500000)
            policy    = st.selectbox("Policy Type", ["Health","Vehicle","Life","Travel"])
            premium   = st.number_input("Premium Amount (₹)", 1000, 100000, 10000)
            prev      = st.number_input("Previous Claims", 0, 20, 0)
        with col2:
            duration  = st.number_input("Claim Duration (days)", 1, 120, 10)
            hospital  = st.number_input("Hospital Expense (₹)", 1000, 1000000, 50000)
            veh_age   = st.number_input("Vehicle Age (years)", 0, 30, 2)
            claim_amt = st.number_input("Claim Amount (₹)", 0, 2000000, 100000)
            fraud     = st.selectbox("Fraud Risk", [0, 1])

        submitted = st.form_submit_button("✅ Add Row")
        if submitted:
            new_row = {
                "CustomerAge": age, "AnnualIncome": income,
                "PolicyType": policy, "PremiumAmount": premium,
                "PreviousClaims": prev, "ClaimDuration": duration,
                "HospitalExpense": hospital, "VehicleAge": veh_age,
                "ClaimAmount": claim_amt, "FraudRisk": fraud
            }
            st.session_state.df = pd.concat(
                [st.session_state.df, pd.DataFrame([new_row])],
                ignore_index=True
            )
            st.success("✅ Row added successfully!")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🧹 Proceed to Clean File"):
            st.session_state.step = "clean"
            st.rerun()
    with col2:
        if st.button("⬅️ Back to Upload"):
            st.session_state.step = "upload"
            st.rerun()

# ═════════════════════════════════════════════════════════════
# STEP 3 — CLEAN
# ═════════════════════════════════════════════════════════════
def step_clean():
    st.title("🧹 Data Cleaning")
    df = st.session_state.df.copy()

    st.markdown("### Before Cleaning")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Missing Values", df.isnull().sum().sum())
    col3.metric("Duplicate Rows", df.duplicated().sum())

    if st.button("🚀 Run Cleaning"):
        # Drop duplicates
        before = len(df)
        df = df.drop_duplicates()
        dup_removed = before - len(df)

        # Fill missing numeric with median
        num_cols = df.select_dtypes(include=np.number).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())

        # Fill missing categorical with mode
        cat_cols = df.select_dtypes(include='object').columns
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0])

        st.session_state.df = df
        st.success(f"✅ Cleaning done! Removed {dup_removed} duplicates. Missing values filled.")

        st.markdown("### After Cleaning")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", df.shape[0])
        col2.metric("Missing Values", df.isnull().sum().sum())
        col3.metric("Duplicate Rows", df.duplicated().sum())

        st.dataframe(df.head())

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊 Proceed to EDA & ML Analysis"):
            st.session_state.step = "eda_ml"
            st.rerun()
    with col2:
        # Download cleaned file
        csv = st.session_state.df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download Cleaned CSV",
            csv,
            "cleaned_insurance_data.csv",
            "text/csv"
        )

# ═════════════════════════════════════════════════════════════
# STEP 4 — EDA + ML
# ═════════════════════════════════════════════════════════════
def step_eda_ml():
    df = st.session_state.df.copy()

    st.title("📊 EDA & Machine Learning Analysis")

    # ── Tabs ─────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 EDA", "📉 Linear Regression", "🔍 Logistic Regression", "⬇️ Download & Exit"
    ])

    # ─── TAB 1: EDA ──────────────────────────────────────────
    with tab1:
        st.header("Exploratory Data Analysis")

        # Summary Stats
        st.subheader("📋 Summary Statistics")
        st.dataframe(df.describe())

        # KPI Cards
        st.subheader("📌 Key Metrics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", df.shape[0])
        c2.metric("Total Claim Amount", f"₹{df['ClaimAmount'].sum():,.0f}")
        c3.metric("Total Premium Collected", f"₹{df['PremiumAmount'].sum():,.0f}")
        c4.metric("Fraud Risk Count", df['FraudRisk'].sum())

        st.markdown("---")

        # Charts row 1
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Age Distribution")
            fig, ax = plt.subplots(figsize=(6,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            ax.hist(df['CustomerAge'], bins=20, color='#C8860A', edgecolor='black')
            ax.set_xlabel("Age", color='white')
            ax.set_ylabel("Count", color='white')
            ax.tick_params(colors='white')
            ax.set_title("Customer Age Distribution", color='#E8A820')
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("Policy Type Count")
            fig, ax = plt.subplots(figsize=(6,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            df['PolicyType'].value_counts().plot(
                kind='bar', ax=ax,
                color=['#C8860A','#E8A820','#E86E1A','#F5C842'],
                edgecolor='black'
            )
            ax.set_xlabel("Policy Type", color='white')
            ax.set_ylabel("Count", color='white')
            ax.tick_params(colors='white')
            ax.set_title("Policy Type Distribution", color='#E8A820')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()

        # Charts row 2
        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Claim Amount by Policy Type")
            fig, ax = plt.subplots(figsize=(6,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            sns.boxplot(
                data=df, x='PolicyType', y='ClaimAmount',
                palette=['#C8860A','#E8A820','#E86E1A','#F5C842'], ax=ax
            )
            ax.set_xlabel("Policy Type", color='white')
            ax.set_ylabel("Claim Amount", color='white')
            ax.tick_params(colors='white')
            ax.set_title("Claim Amount Boxplot by Policy", color='#E8A820')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()

        with col4:
            st.subheader("Fraud Risk Distribution")
            fig, ax = plt.subplots(figsize=(6,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            fraud_counts = df['FraudRisk'].value_counts()
            ax.pie(
                fraud_counts,
                labels=['Low Risk (0)', 'High Risk (1)'],
                colors=['#C8860A', '#E86E1A'],
                autopct='%1.1f%%',
                textprops={'color': 'white'}
            )
            ax.set_title("Fraud Risk Distribution", color='#E8A820')
            st.pyplot(fig)
            plt.close()

        # Correlation Heatmap
        st.subheader("🔥 Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#1A1A1A')
        ax.set_facecolor('#1A1A1A')
        num_df = df.select_dtypes(include=np.number)
        sns.heatmap(
            num_df.corr(), annot=True, fmt='.2f',
            cmap='YlOrBr', ax=ax,
            annot_kws={"size": 9}
        )
        ax.set_title("Feature Correlation Heatmap", color='#E8A820')
        ax.tick_params(colors='white')
        st.pyplot(fig)
        plt.close()

        # Scatter: Age vs Claim Amount
        st.subheader("Age vs Claim Amount")
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#1A1A1A')
        ax.set_facecolor('#1A1A1A')
        ax.scatter(df['CustomerAge'], df['ClaimAmount'], color='#C8860A', alpha=0.4, s=20)
        ax.set_xlabel("Customer Age", color='white')
        ax.set_ylabel("Claim Amount", color='white')
        ax.tick_params(colors='white')
        ax.set_title("Age vs Claim Amount", color='#E8A820')
        st.pyplot(fig)
        plt.close()

    # ─── TAB 2: Linear Regression ────────────────────────────
    with tab2:
        st.header("Linear Regression — Predicting Claim Amount")

        # Encode categorical
        df_ml = df.copy()
        le = LabelEncoder()
        df_ml['PolicyType'] = le.fit_transform(df_ml['PolicyType'])

        X = df_ml.drop(columns=['ClaimAmount', 'FraudRisk'])
        y = df_ml['ClaimAmount']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model_lr = LinearRegression()
        model_lr.fit(X_train, y_train)

        y_pred_train = model_lr.predict(X_train)
        y_pred_test  = model_lr.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred_test)
        mse  = mean_squared_error(y_test, y_pred_test)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)

        # Metrics
        st.subheader("📊 Model Performance")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE",      f"₹{mae:,.0f}")
        c2.metric("RMSE",     f"₹{rmse:,.0f}")
        c3.metric("R² (Test)",  f"{r2:.4f}")
        c4.metric("R² (Train)", f"{r2_train:.4f}")

        # Fit analysis
        st.subheader("🔍 Model Fit Analysis")
        diff = abs(r2_train - r2)
        if r2 > 0.85:
            st.success(f"✅ **Good Fit** — R² Test: {r2:.4f}, R² Train: {r2_train:.4f}")
        elif diff > 0.1:
            st.warning(f"⚠️ **Overfitting** — Train R²: {r2_train:.4f} >> Test R²: {r2:.4f}")
        else:
            st.error(f"❌ **Underfitting** — R² is low: {r2:.4f}")

        # Actual vs Predicted
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Actual vs Predicted")
            fig, ax = plt.subplots(figsize=(6,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            ax.scatter(y_test, y_pred_test, color='#C8860A', alpha=0.4, s=15)
            ax.plot([y_test.min(), y_test.max()],
                    [y_test.min(), y_test.max()], 'w--', lw=1)
            ax.set_xlabel("Actual", color='white')
            ax.set_ylabel("Predicted", color='white')
            ax.tick_params(colors='white')
            ax.set_title("Actual vs Predicted Claim Amount", color='#E8A820')
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("Residuals")
            residuals = y_test - y_pred_test
            fig, ax = plt.subplots(figsize=(6,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            ax.hist(residuals, bins=30, color='#E86E1A', edgecolor='black')
            ax.set_xlabel("Residual", color='white')
            ax.set_ylabel("Frequency", color='white')
            ax.tick_params(colors='white')
            ax.set_title("Residual Distribution", color='#E8A820')
            st.pyplot(fig)
            plt.close()

    # ─── TAB 3: Logistic Regression ──────────────────────────
    with tab3:
        st.header("Logistic Regression — Predicting Fraud Risk")

        df_clf = df.copy()
        le2 = LabelEncoder()
        df_clf['PolicyType'] = le2.fit_transform(df_clf['PolicyType'])

        X2 = df_clf.drop(columns=['FraudRisk', 'ClaimAmount'])
        y2 = df_clf['FraudRisk']

        X2_train, X2_test, y2_train, y2_test = train_test_split(
            X2, y2, test_size=0.2, random_state=42
        )

        model_log = LogisticRegression(max_iter=1000)
        model_log.fit(X2_train, y2_train)
        y2_pred = model_log.predict(X2_test)
        y2_prob = model_log.predict_proba(X2_test)[:, 1]

        # Classification report
        st.subheader("📋 Classification Report")
        report = classification_report(y2_test, y2_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.format("{:.3f}"))

        # Confusion matrix + ROC side by side
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y2_test, y2_pred)
            fig, ax = plt.subplots(figsize=(5,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            sns.heatmap(
                cm, annot=True, fmt='d',
                cmap='YlOrBr', ax=ax,
                xticklabels=['Low Risk','High Risk'],
                yticklabels=['Low Risk','High Risk'],
                annot_kws={"size": 14}
            )
            ax.set_ylabel("Actual", color='white')
            ax.set_xlabel("Predicted", color='white')
            ax.tick_params(colors='white')
            ax.set_title("Confusion Matrix", color='#E8A820')
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("ROC Curve")
            fpr, tpr, _ = roc_curve(y2_test, y2_prob)
            roc_auc = auc(fpr, tpr)
            fig, ax = plt.subplots(figsize=(5,4))
            fig.patch.set_facecolor('#1A1A1A')
            ax.set_facecolor('#1A1A1A')
            ax.plot(fpr, tpr, color='#C8860A', lw=2,
                    label=f'AUC = {roc_auc:.4f}')
            ax.plot([0,1],[0,1], color='gray', linestyle='--')
            ax.set_xlabel("False Positive Rate", color='white')
            ax.set_ylabel("True Positive Rate", color='white')
            ax.tick_params(colors='white')
            ax.set_title("ROC Curve", color='#E8A820')
            ax.legend(facecolor='#1A1A1A', labelcolor='white')
            st.pyplot(fig)
            plt.close()

        # AUC score + interpretation
        st.subheader("🎯 AUC Score")
        c1, c2 = st.columns(2)
        c1.metric("AUC Score", f"{roc_auc:.4f}")
        if roc_auc >= 0.9:
            c2.success("🏆 Excellent classifier performance")
        elif roc_auc >= 0.8:
            c2.success("✅ Good classifier performance")
        elif roc_auc >= 0.7:
            c2.warning("⚠️ Average classifier performance")
        else:
            c2.error("❌ Poor classifier performance")

    # ─── TAB 4: Download & Exit ──────────────────────────────
    with tab4:
        st.header("⬇️ Download & Exit")
        st.success("🎉 Analysis complete! Download your results below.")

        col1, col2 = st.columns(2)

        with col1:
            # Download final CSV
            csv = df.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Download Final CSV",
                csv,
                "final_insurance_data.csv",
                "text/csv",
                use_container_width=True
            )

        with col2:
            if st.button("🔄 Start Over (New File)", use_container_width=True):
                st.session_state.df = None
                st.session_state.step = "upload"
                st.rerun()

        st.markdown("---")
        st.markdown("**Insurance Claim Risk & Analytics System** — Built with Python & Streamlit")

# ═════════════════════════════════════════════════════════════
# ROUTER
# ═════════════════════════════════════════════════════════════
if st.session_state.step == "upload":
    step_upload()
elif st.session_state.step == "add_row":
    step_add_row()
elif st.session_state.step == "clean":
    step_clean()
elif st.session_state.step == "eda_ml":
    step_eda_ml()