from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(r"C:\Users\nicky\Desktop\dropout")
MODELS_DIR   = PROJECT_ROOT / "models"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
FIGURES_DIR  = OUTPUTS_DIR / "figures"
DATA_PATH    = Path(r"C:\Users\nicky\Documents\zimbabwe_student_dropout (1).csv")

# --- Model registry ----------------------------------------------------------
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest":       "random_forest.joblib",
    "Decision Tree":       "decision_tree.joblib",
}

MODEL_METRICS = {
    "Logistic Regression": {"Accuracy": 0.5087, "Precision": 0.6649,
                             "Recall": 0.4839, "F1-Score": 0.5602, "ROC-AUC": 0.5233},
    "Random Forest":       {"Accuracy": 0.5007, "Precision": 0.6629,
                             "Recall": 0.4635, "F1-Score": 0.5456, "ROC-AUC": 0.5204},
    "Decision Tree":       {"Accuracy": 0.4926, "Precision": 0.6613,
                             "Recall": 0.4412, "F1-Score": 0.5293, "ROC-AUC": 0.5158},
}

MODEL_COLORS = {
    "Logistic Regression": "#21c354",
    "Random Forest":       "#3498db",
    "Decision Tree":       "#e67e22",
}

# --- Page config -------------------------------------------------------------
st.set_page_config(
    page_title="Zimbabwe Student Dropout Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS --------------------------------------------------------------
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px; border-radius: 12px; color: white; text-align: center;
        margin: 5px 0;
    }
    .metric-card h2 { font-size: 2rem; margin: 0; }
    .metric-card p  { font-size: 0.9rem; margin: 0; opacity: 0.85; }
    .risk-high {
        background: #ff4b4b; color: white; padding: 16px 24px;
        border-radius: 8px; font-size: 1.3rem; font-weight: bold;
        text-align: center; margin-bottom: 12px;
    }
    .risk-low {
        background: #21c354; color: white; padding: 16px 24px;
        border-radius: 8px; font-size: 1.3rem; font-weight: bold;
        text-align: center; margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# --- Cached loaders ----------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset (523k rows)...")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        mode = df[col].mode()
        df[col] = df[col].fillna(mode[0] if len(mode) > 0 else "Unknown")
    return df


@st.cache_resource(show_spinner="Loading model...")
def load_named_model(name: str):
    path = MODELS_DIR / MODEL_FILES[name]
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_constants() -> dict:
    path = MODELS_DIR / "fe_constants.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_metadata() -> dict:
    path = MODELS_DIR / "model_metadata.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --- Feature engineering helper ----------------------------------------------
def engineer_features(row: dict, constants: dict) -> dict:
    max_attendance = constants.get("max_attendance", 100.0)
    max_lms        = constants.get("max_lms", 50.0)
    max_income     = constants.get("max_income", 5000.0)

    row["academic_engagement"] = (
        (row["attendance_rate"] / max_attendance) * 0.6 +
        (row["lms_logins"]      / max_lms)        * 0.4
    )

    income_risk   = 1.0 - (row["family_income"] / max_income)
    fees_risk     = 0.0 if "full" in str(row["fees_paid"]).lower() else 1.0
    internet_map  = {"Good": 0.0, "Moderate": 0.5, "Poor": 1.0}
    internet_risk = internet_map.get(row["internet_access"], 0.5)

    row["socio_economic_risk"] = income_risk * 0.5 + fees_risk * 0.3 + internet_risk * 0.2
    return row


# --- Sidebar navigation ------------------------------------------------------
st.sidebar.title("🎓 Dropout Predictor")
st.sidebar.markdown("**Zimbabwe Student Dataset**")
page = st.sidebar.radio(
    "Navigate to",
    ["Home", "Data Exploration", "Model Performance", "Predict Dropout"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.caption("Port 8502  |  3 models available")

models_ready = all((MODELS_DIR / f).exists() for f in MODEL_FILES.values())
if not models_ready:
    st.sidebar.warning("One or more model files missing. Run the notebook first.")


# =============================================================================
# PAGE 1 — HOME
# =============================================================================
if page == "Home":
    st.title("🎓 Zimbabwe Student Dropout Prediction System")
    st.markdown(
        "Predict and analyse dropout risk using machine learning "
        "trained on **523,574 student records**."
    )

    df   = load_data()
    meta = load_metadata()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="metric-card"><h2>{len(df):,}</h2><p>Total Students</p></div>',
            unsafe_allow_html=True,
        )
    with col2:
        rate = df["dropout"].mean()
        st.markdown(
            f'<div class="metric-card"><h2>{rate:.1%}</h2><p>Dropout Rate</p></div>',
            unsafe_allow_html=True,
        )
    with col3:
        enrolled = int((df["dropout"] == 0).sum())
        st.markdown(
            f'<div class="metric-card"><h2>{enrolled:,}</h2><p>Enrolled</p></div>',
            unsafe_allow_html=True,
        )
    with col4:
        dropouts = int((df["dropout"] == 1).sum())
        st.markdown(
            f'<div class="metric-card"><h2>{dropouts:,}</h2><p>Dropouts</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Class Distribution")
        counts = df["dropout"].value_counts().reset_index()
        counts.columns = ["Status", "Count"]
        counts["Status"] = counts["Status"].map({0: "Enrolled", 1: "Dropout"})
        fig = px.pie(
            counts, values="Count", names="Status",
            color_discrete_sequence=["#21c354", "#ff4b4b"],
            hole=0.45,
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Dataset Overview")
        best_model_name = meta.get("best_model", "Logistic Regression")
        best_f1         = meta.get("best_f1_score", 0.5602)
        train_n         = meta.get("training_samples", 418859)
        st.markdown(f"""
| Property | Value |
|---|---|
| **Rows** | {len(df):,} |
| **Features** | {len(df.columns) - 1} raw + 2 engineered |
| **Target** | `dropout` (0 = Enrolled, 1 = Dropout) |
| **Best Model** | {best_model_name} |
| **F1-Score** | {best_f1:.4f} |
| **Training samples** | {train_n:,} |
""")
        st.markdown("---")
        st.markdown("**Engineered Features**")
        st.info("**Academic Engagement** — attendance (60%) + LMS logins (40%)")
        st.info("**Socio-Economic Risk** — income risk (50%) + fee risk (30%) + internet risk (20%)")


# =============================================================================
# PAGE 2 — DATA EXPLORATION
# =============================================================================
elif page == "Data Exploration":
    st.title("Data Exploration")

    df = load_data()

    tab1, tab2, tab3 = st.tabs(["Demographics", "Numeric Features", "Correlations"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Dropout Rate by Gender")
            gd = df.groupby("gender")["dropout"].mean().reset_index()
            gd.columns = ["Gender", "Dropout Rate"]
            fig = px.bar(gd, x="Gender", y="Dropout Rate",
                         color="Dropout Rate", color_continuous_scale="RdYlGn_r",
                         text=gd["Dropout Rate"].map("{:.1%}".format))
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Dropout Rate by Location")
            ld = df.groupby("location")["dropout"].mean().reset_index()
            ld.columns = ["Location", "Dropout Rate"]
            fig = px.bar(ld, x="Location", y="Dropout Rate",
                         color="Dropout Rate", color_continuous_scale="RdYlGn_r",
                         text=ld["Dropout Rate"].map("{:.1%}".format))
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Dropout Rate by Internet Access")
            id_ = df.groupby("internet_access")["dropout"].mean().reset_index()
            id_.columns = ["Internet Access", "Dropout Rate"]
            fig = px.bar(id_, x="Internet Access", y="Dropout Rate",
                         color="Dropout Rate", color_continuous_scale="RdYlGn_r",
                         text=id_["Dropout Rate"].map("{:.1%}".format))
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            st.subheader("Dropout Rate by Fees Paid")
            fd = df.groupby("fees_paid")["dropout"].mean().reset_index()
            fd.columns = ["Fees Paid", "Dropout Rate"]
            fig = px.bar(fd, x="Fees Paid", y="Dropout Rate",
                         color="Dropout Rate", color_continuous_scale="RdYlGn_r",
                         text=fd["Dropout Rate"].map("{:.1%}".format))
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Numeric Feature Distributions by Dropout Status")
        numeric_cols = [
            "age", "family_income", "transport_time",
            "study_hours", "attendance_rate", "lms_logins", "stress_level",
        ]
        selected = st.selectbox("Select feature", numeric_cols)

        df_plot = df[[selected, "dropout"]].copy()
        df_plot["Status"] = df_plot["dropout"].map({0: "Enrolled", 1: "Dropout"})

        fig = px.histogram(
            df_plot, x=selected, color="Status",
            color_discrete_map={"Enrolled": "#21c354", "Dropout": "#ff4b4b"},
            barmode="overlay", nbins=50, opacity=0.75, marginal="box",
        )
        fig.update_layout(bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Enrolled — Mean", f"{df.loc[df['dropout'] == 0, selected].mean():.2f}")
        with col_b:
            st.metric("Dropout — Mean",  f"{df.loc[df['dropout'] == 1, selected].mean():.2f}")

    with tab3:
        st.subheader("Correlation Heatmap (Numeric Features)")
        corr = df.select_dtypes(include=[np.number]).corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 3 — MODEL PERFORMANCE
# =============================================================================
elif page == "Model Performance":
    st.title("Model Performance")

    model_results = {
        "Logistic Regression": {"Accuracy": 0.5087, "Precision": 0.6649,
                                 "Recall": 0.4839, "F1-Score": 0.5602, "ROC-AUC": 0.5233},
        "Random Forest":       {"Accuracy": 0.5007, "Precision": 0.6629,
                                 "Recall": 0.4635, "F1-Score": 0.5456, "ROC-AUC": 0.5204},
        "Decision Tree":       {"Accuracy": 0.4926, "Precision": 0.6613,
                                 "Recall": 0.4412, "F1-Score": 0.5293, "ROC-AUC": 0.5158},
    }

    results_df = (
        pd.DataFrame(model_results).T
        .reset_index()
        .rename(columns={"index": "Model"})
        .sort_values("F1-Score", ascending=False)
        .reset_index(drop=True)
    )

    st.subheader("All Models — Test Set Metrics")
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    st.dataframe(
        results_df.style
            .highlight_max(subset=metric_cols, color="#d4f5d4")
            .format({c: "{:.4f}" for c in metric_cols}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("F1-Score Comparison")
        fig = px.bar(
            results_df, x="Model", y="F1-Score",
            color="Model", text="F1-Score",
            color_discrete_sequence=["#21c354", "#3498db", "#e67e22"],
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, 0.7])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("All Metrics — Radar Chart")
        fig = go.Figure()
        colors = ["#21c354", "#3498db", "#e67e22"]
        for i, row in results_df.iterrows():
            vals = [row[m] for m in metric_cols]
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=metric_cols + [metric_cols[0]],
                fill="toself", name=row["Model"],
                line_color=colors[i], opacity=0.7,
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0.4, 0.75])),
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Saved Figure Assets")
    fig_map = {
        "EDA Dashboard":      FIGURES_DIR / "eda_dashboard.png",
        "Model Comparison":   FIGURES_DIR / "model_comparison.png",
        "Confusion Matrix":   FIGURES_DIR / "confusion_matrix.png",
        "Feature Importance": FIGURES_DIR / "feature_importances.png",
    }
    available = {k: v for k, v in fig_map.items() if v.exists()}
    if available:
        cols = st.columns(len(available))
        for col, (title, path) in zip(cols, available.items()):
            with col:
                st.caption(title)
                st.image(str(path), use_container_width=True)
    else:
        st.info("Run the notebook to generate figure files in outputs/figures/.")

    st.markdown("---")
    st.subheader("Best Model: Logistic Regression")
    st.markdown("""
- **Solver:** `saga` (fastest for large datasets)
- **Max iterations:** 300
- **Class weight:** `balanced` (handles 65% dropout class imbalance)
- **Parallel jobs:** `-1` (all CPU cores)
- **Training samples:** 418,859 (80% split)
- **Test samples:** 104,715 (20% split)
""")


# =============================================================================
# PAGE 4 — PREDICT DROPOUT
# =============================================================================
elif page == "Predict Dropout":
    st.title("Predict Student Dropout Risk")
    st.markdown("Fill in the student profile, choose a model, and click **Predict**.")

    if not models_ready:
        st.error(
            "Model files not found. "
            "Please run the Jupyter notebook (`Untitled10.ipynb`) first."
        )
        st.stop()

    constants = load_constants()

    # --- Model selector (outside form so it re-renders immediately) ----------
    st.markdown("### Select Model")
    model_choice = st.radio(
        "Which model should make the prediction?",
        list(MODEL_FILES.keys()) + ["Compare All 3 Models"],
        horizontal=True,
        index=0,
    )

    # Show quick metrics for the chosen model (or all three)
    names_to_show = list(MODEL_FILES.keys()) if model_choice == "Compare All 3 Models" else [model_choice]
    metric_cols_display = st.columns(len(names_to_show))
    for col, name in zip(metric_cols_display, names_to_show):
        m = MODEL_METRICS[name]
        color = MODEL_COLORS[name]
        best_tag = " ★ Best" if name == "Logistic Regression" else ""
        col.markdown(
            f"<div style='border-left:4px solid {color}; padding:8px 12px; "
            f"background:#f8f9fa; border-radius:4px;'>"
            f"<b>{name}{best_tag}</b><br>"
            f"F1: <b>{m['F1-Score']:.4f}</b> &nbsp; Acc: {m['Accuracy']:.4f}<br>"
            f"Precision: {m['Precision']:.4f} &nbsp; Recall: {m['Recall']:.4f}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --- Input form ----------------------------------------------------------
    with st.form("prediction_form"):
        st.subheader("Student Information")
        col1, col2, col3 = st.columns(3)

        with col1:
            age             = st.number_input("Age", min_value=15, max_value=60, value=20)
            gender          = st.selectbox("Gender", ["Male", "Female"])
            location        = st.selectbox("Location", ["Urban", "Rural"])
            family_income   = st.number_input(
                "Family Income (USD/month)", min_value=0.0, max_value=5000.0,
                value=300.0, step=10.0,
            )
            internet_access = st.selectbox("Internet Access", ["Good", "Moderate", "Poor"])

        with col2:
            electricity     = st.selectbox("Electricity Reliability", ["High", "Medium", "Low"])
            transport_time  = st.slider("Transport Time (min)", 0, 120, 30)
            study_hours     = st.slider("Study Hours per Day", 0.0, 12.0, 3.0, step=0.5)
            attendance_rate = st.slider("Attendance Rate (%)", 0.0, 100.0, 70.0, step=0.5)
            lms_logins      = st.number_input(
                "LMS Logins (per semester)", min_value=0, max_value=50, value=5,
            )

        with col3:
            previous_grade = st.selectbox(
                "Previous Grade (GPA)",
                ["1.0", "1.5", "2.0", "2.1", "2.2", "3.0", "3.5", "4.0"],
            )
            fees_paid     = st.selectbox("Fees Paid", ["Full", "Partial", "None"])
            part_time_job = st.selectbox("Part-Time Job", ["No", "Yes"])
            stress_level  = st.slider("Stress Level (0-10)", 0.0, 10.0, 5.0, step=0.5)

        submitted = st.form_submit_button("Predict Dropout Risk", use_container_width=True)

    if submitted:
        base_row = {
            "age":                     age,
            "gender":                  gender,
            "location":                location,
            "family_income":           family_income,
            "internet_access":         internet_access,
            "electricity_reliability": electricity,
            "transport_time":          transport_time,
            "study_hours":             study_hours,
            "attendance_rate":         attendance_rate,
            "lms_logins":              lms_logins,
            "previous_grade":          previous_grade,
            "fees_paid":               fees_paid,
            "part_time_job":           part_time_job,
            "stress_level":            stress_level,
        }
        base_row  = engineer_features(base_row, constants)
        # fees_paid was coerced to numeric (all NaN) during notebook training;
        # pass NaN so the model's numeric imputer doesn't receive a string.
        base_row["fees_paid"] = float("nan")
        input_df  = pd.DataFrame([base_row])

        st.markdown("---")
        st.subheader("Prediction Result")

        # Engineered feature summary (same regardless of model)
        ef1, ef2 = st.columns(2)
        with ef1:
            st.metric(
                "Academic Engagement Score",
                f"{base_row['academic_engagement']:.3f}",
                help="attendance/max x 0.6 + LMS logins/max x 0.4. Higher = more engaged.",
            )
        with ef2:
            st.metric(
                "Socio-Economic Risk Score",
                f"{base_row['socio_economic_risk']:.3f}",
                help="income_risk x 0.5 + fees_risk x 0.3 + internet_risk x 0.2. Higher = more at-risk.",
            )

        st.markdown("---")

        # --- Single model result ---------------------------------------------
        if model_choice != "Compare All 3 Models":
            model        = load_named_model(model_choice)
            prediction   = model.predict(input_df)[0]
            probability  = model.predict_proba(input_df)[0]
            dropout_prob = float(probability[1])
            color        = MODEL_COLORS[model_choice]

            col_res, col_gauge = st.columns([1, 2])
            with col_res:
                risk_label = "HIGH DROPOUT RISK" if prediction == 1 else "LOW DROPOUT RISK"
                risk_color = "#ff4b4b"            if prediction == 1 else "#21c354"
                st.markdown(
                    f"<div style='background:{risk_color}; color:white; padding:16px; "
                    f"border-radius:8px; font-size:1.3rem; font-weight:bold; "
                    f"text-align:center; margin-bottom:12px;'>{risk_label}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div style='border-left:4px solid {color}; padding:6px 12px; "
                    f"background:#f8f9fa; border-radius:4px; margin-bottom:10px;'>"
                    f"<b>Model:</b> {model_choice}</div>",
                    unsafe_allow_html=True,
                )
                st.metric("Dropout Probability", f"{dropout_prob:.1%}")
                st.metric("Enrolled Probability", f"{float(probability[0]):.1%}")

            with col_gauge:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=dropout_prob * 100,
                    number={"suffix": "%", "font": {"size": 36}},
                    title={"text": f"Dropout Probability ({model_choice})"},
                    gauge={
                        "axis":  {"range": [0, 100]},
                        "bar":   {"color": "#ff4b4b" if prediction == 1 else "#21c354"},
                        "steps": [
                            {"range": [0,  40], "color": "#d4f5d4"},
                            {"range": [40, 65], "color": "#fff3cd"},
                            {"range": [65, 100], "color": "#ffd4d4"},
                        ],
                        "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
                    },
                ))
                fig.update_layout(height=300, margin=dict(t=40, b=10, l=20, r=20))
                st.plotly_chart(fig, use_container_width=True)

        # --- Compare all 3 models --------------------------------------------
        else:
            st.markdown("#### All 3 Models Side-by-Side")
            result_cols = st.columns(3)
            gauge_data  = []

            for col, name in zip(result_cols, MODEL_FILES.keys()):
                mdl          = load_named_model(name)
                pred         = mdl.predict(input_df)[0]
                prob         = mdl.predict_proba(input_df)[0]
                dp           = float(prob[1])
                color        = MODEL_COLORS[name]
                risk_label   = "HIGH DROPOUT RISK" if pred == 1 else "LOW DROPOUT RISK"
                risk_color   = "#ff4b4b"            if pred == 1 else "#21c354"
                gauge_data.append((name, dp, pred, color))

                with col:
                    st.markdown(
                        f"<div style='border-left:4px solid {color}; padding:6px 12px; "
                        f"background:#f8f9fa; border-radius:4px; margin-bottom:8px;'>"
                        f"<b>{name}</b></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div style='background:{risk_color}; color:white; padding:10px; "
                        f"border-radius:6px; font-weight:bold; text-align:center; "
                        f"margin-bottom:8px;'>{risk_label}</div>",
                        unsafe_allow_html=True,
                    )
                    st.metric("Dropout Probability", f"{dp:.1%}")
                    st.metric("Enrolled Probability", f"{float(prob[0]):.1%}")
                    m = MODEL_METRICS[name]
                    st.caption(
                        f"F1: {m['F1-Score']:.4f}  |  "
                        f"Acc: {m['Accuracy']:.4f}  |  "
                        f"AUC: {m['ROC-AUC']:.4f}"
                    )

            # Combined gauge comparison
            st.markdown("---")
            st.markdown("#### Dropout Probability Comparison")
            fig = go.Figure()
            for name, dp, pred, color in gauge_data:
                fig.add_trace(go.Bar(
                    x=[name], y=[dp * 100],
                    marker_color=color,
                    text=[f"{dp:.1%}"],
                    textposition="outside",
                    name=name,
                ))
            fig.add_hline(y=50, line_dash="dash", line_color="black",
                          annotation_text="50% threshold", annotation_position="right")
            fig.update_layout(
                yaxis=dict(title="Dropout Probability (%)", range=[0, 110]),
                xaxis_title="Model",
                showlegend=False,
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)
