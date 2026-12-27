import ast
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

st.set_page_config(page_title="Telco Churn Dashboard", layout="wide", initial_sidebar_state="collapsed")

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_PATH = os.path.join(ROOT, "dataset", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
RESULT_DIR = os.path.join(ROOT, "results")

NAVY, TEAL, CORAL, AMBER, SLATE = "#1F3A5F", "#2A9D8F", "#E76F51", "#E9C46A", "#64748B"
PALETTE = [NAVY, TEAL, CORAL, AMBER, "#6D597A", "#4CC9F0"]
STATUS_COLORS = {"Stayed": TEAL, "Churned": CORAL}
INTERNET_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "num_services"]
RANDOM_STATE = 42

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1300px;}
    #MainMenu, footer {visibility: hidden;}
    .hero {background: linear-gradient(120deg, #1F3A5F 0%, #2A6F97 100%); padding: 1.5rem 1.8rem;
           border-radius: 14px; color: white; margin-bottom: 1.1rem;}
    .hero h1 {margin: 0; font-size: 1.8rem; font-weight: 700; color: white; padding: 0;}
    .hero p {margin: .35rem 0 0 0; font-size: .95rem; color: #D6E4F0;}
    .kpi {background: white; border: 1px solid #E2E8F0; border-left: 5px solid var(--c); border-radius: 10px;
          padding: .85rem 1rem; height: 100%;}
    .kpi .label {font-size: .72rem; color: #64748B; text-transform: uppercase; letter-spacing: .05em;}
    .kpi .value {font-size: 1.6rem; font-weight: 700; color: #1F3A5F; line-height: 1.25;}
    .kpi .note {font-size: .75rem; color: #64748B;}
    .section-title {font-size: 1.05rem; font-weight: 700; color: #1F3A5F; margin: 1.1rem 0 .5rem 0;}
    .result {border-radius: 12px; padding: 1rem 1.2rem; margin-top: .5rem; color: #1E293B;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data steps
def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """The same cleaning, feature engineering and encoding as the notebook."""
    d = raw.copy()
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    d.loc[d["TotalCharges"].isna() & (d["tenure"] == 0), "TotalCharges"] = 0
    d["TotalCharges"] = d["TotalCharges"].fillna(d["TotalCharges"].median())
    d = d.drop(columns=["customerID"], errors="ignore")
    d["MultipleLines"] = d["MultipleLines"].replace("No phone service", "No")
    for col in INTERNET_COLS:
        d[col] = d[col].replace("No internet service", "No")
    d["num_services"] = (d[["PhoneService", "MultipleLines"] + INTERNET_COLS] == "Yes").sum(axis=1)
    d["avg_monthly_spend"] = d["TotalCharges"] / d["tenure"].replace(0, 1)
    d["Churn"] = d["Churn"].map({"No": 0, "Yes": 1})
    text_cols = d.select_dtypes(exclude="number").columns.tolist()
    binary = [c for c in text_cols if d[c].nunique() == 2]
    multi = [c for c in text_cols if d[c].nunique() > 2]
    for c in binary:
        values = sorted(d[c].unique())
        d[c] = d[c].map({values[0]: 0, values[1]: 1})
    return pd.get_dummies(d, columns=multi, drop_first=True, dtype=int)


def parse_params(text: str) -> dict:
    cleaned = re.sub(r"np\.\w+\(([^)]*)\)", r"\1", str(text))
    try:
        return ast.literal_eval(cleaned)
    except (ValueError, SyntaxError):
        return {}


@st.cache_data
def load_results():
    out = {}
    for key, name in [("comp", "model_comparison.csv"), ("tune", "tuning_results.csv"),
                      ("summary", "dataset_summary.json")]:
        path = os.path.join(RESULT_DIR, name)
        if os.path.exists(path):
            if name.endswith(".csv"):
                out[key] = pd.read_csv(path, index_col="Model")
            else:
                out[key] = pd.read_json(path, typ="series")
    return out


@st.cache_data
def load_raw():
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner="Training the tuned models (first load only)...")
def train_models():
    raw = load_raw()
    enc = prepare(raw)
    X, y = enc.drop(columns="Churn"), enc["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    scaler = StandardScaler().fit(X_train[NUM_COLS])
    X_train_s, X_test_s = X_train.copy(), X_test.copy()
    X_train_s[NUM_COLS] = scaler.transform(X_train[NUM_COLS])
    X_test_s[NUM_COLS] = scaler.transform(X_test[NUM_COLS])

    tune = load_results().get("tune")
    best = {n: parse_params(tune.loc[n, "Best Parameters"]) if tune is not None and n in tune.index else {}
            for n in ["Logistic Regression", "Random Forest", "XGBoost"]}
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **best["Logistic Regression"]),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **best["Random Forest"]),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, **best["XGBoost"]),
    }
    metrics = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        pred, prob = model.predict(X_test_s), model.predict_proba(X_test_s)[:, 1]
        metrics[name] = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
                         "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
                         "ROC-AUC": roc_auc_score(y_test, prob)}
    return {"models": models, "scaler": scaler, "columns": X.columns.tolist(), "metrics": metrics, "params": best}


def predict_customer(bundle, model_name, customer: dict):
    raw = load_raw()
    row = pd.DataFrame([{**customer, "customerID": "NEW", "Churn": "No"}])[raw.columns]
    encoded = prepare(pd.concat([raw, row], ignore_index=True)).drop(columns="Churn")
    x = encoded.iloc[[-1]][bundle["columns"]].copy()
    x[NUM_COLS] = bundle["scaler"].transform(x[NUM_COLS])
    model = bundle["models"][model_name]
    return float(model.predict_proba(x)[0, 1]), x


# ------------------------------------------------------------------- helpers
def style(fig, title, height=380):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=NAVY), x=0.01), height=height,
        margin=dict(l=10, r=10, t=55, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=12, color="#334155"),
        legend=dict(orientation="h", y=-0.2, x=0, title_text=""), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0")
    return fig


def show(fig):
    with st.container(border=True):
        st.plotly_chart(fig, config={"displaylogo": False})


def kpi(label, value, note, color):
    return (f'<div class="kpi" style="--c:{color}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="note">{note}</div></div>')


# ---------------------------------------------------------------------- page
if not os.path.exists(DATA_PATH):
    st.error("Could not find dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv. Upload the dataset to the repository's dataset folder.")
    st.stop()

raw = load_raw()
res = load_results()
comp, tune, summary = res.get("comp"), res.get("tune"), res.get("summary")
churn_rate = (raw["Churn"] == "Yes").mean() * 100

st.markdown(
    """
    <div class="hero">
      <h1>Telco Customer Churn Prediction</h1>
      <p>Six machine learning models compared on 7,000+ telecom customers, with a live churn-risk estimator</p>
    </div>
    """,
    unsafe_allow_html=True,
)

cards = st.columns(4)
cards[0].markdown(kpi("Customers", f"{len(raw):,}", f"{raw.shape[1]} columns in the raw file", NAVY), unsafe_allow_html=True)
cards[1].markdown(kpi("Churn rate", f"{churn_rate:.1f}%", "customers who left", CORAL), unsafe_allow_html=True)
if comp is not None:
    b = comp["F1"].idxmax()
    cards[2].markdown(kpi("Best baseline model", b, f"F1 {comp.loc[b, 'F1']:.3f}", TEAL), unsafe_allow_html=True)
if tune is not None:
    t = tune["Tuned F1"].idxmax()
    cards[3].markdown(kpi("Best tuned model", t, f"F1 {tune.loc[t, 'Tuned F1']:.3f}, recall {tune.loc[t, 'Tuned Recall']:.3f}", AMBER),
                      unsafe_allow_html=True)

st.write("")
tab_over, tab_models, tab_predict, tab_explore = st.tabs(["Overview", "Model comparison", "Predict churn", "Explore the data"])

# ------------------------------------------------------------------- overview
with tab_over:
    st.markdown('<div class="section-title">What the data says</div>', unsafe_allow_html=True)
    plot = raw.assign(churned=(raw["Churn"] == "Yes"))
    c1, c2 = st.columns(2)
    with c1:
        g = (plot.groupby("Contract")["churned"].mean() * 100).reset_index()
        g.columns = ["Contract", "Churn rate (%)"]
        fig = px.bar(g.sort_values("Churn rate (%)", ascending=False), x="Contract", y="Churn rate (%)",
                     text=g.sort_values("Churn rate (%)", ascending=False)["Churn rate (%)"].round(1).astype(str) + "%",
                     color_discrete_sequence=[NAVY])
        fig.update_traces(textposition="outside")
        show(style(fig, "Churn rate by contract type"))
    with c2:
        fig = px.histogram(plot.assign(Status=plot["churned"].map({True: "Churned", False: "Stayed"})), x="tenure",
                           color="Status", nbins=36, barmode="stack", color_discrete_map=STATUS_COLORS,
                           labels={"tenure": "Tenure (months)", "count": "Customers"})
        show(style(fig, "Tenure of customers who stayed and who churned"))
    st.markdown("""
    **How to read this project.** I cleaned the data, trained six models on the same training set, and compared them on
    accuracy, precision, recall, F1 and ROC-AUC. Only about a quarter of customers churn, so accuracy alone is misleading
    and I judged the models mainly on F1 and recall. The best three were then tuned with a cross-validated search.
    """)

# ---------------------------------------------------------- model comparison
with tab_models:
    if comp is None:
        st.info("Add results/model_comparison.csv to the repository to see the comparison.")
    else:
        st.markdown('<div class="section-title">All six models on the test set</div>', unsafe_allow_html=True)
        metrics = st.multiselect("Metrics to chart", ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                 default=["Accuracy", "Precision", "Recall", "F1"])
        if metrics:
            long = comp[metrics].reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", color_discrete_sequence=PALETTE)
            fig.update_yaxes(range=[0, 1])
            show(style(fig, "Model comparison", 420))
        table = comp[["Training Time (s)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV F1 (5-fold)"]]
        st.dataframe(table.sort_values("F1", ascending=False).style.format("{:.3f}").highlight_max(axis=0, color="#D8F0EC"))
        c1, c2 = st.columns(2)
        with c1:
            t = comp["Training Time (s)"].sort_values().reset_index()
            fig = px.bar(t, x="Training Time (s)", y="Model", orientation="h", color_discrete_sequence=[TEAL],
                         text=t["Training Time (s)"].round(2).astype(str) + " s")
            show(style(fig, "Training time", 340))
        with c2:
            fig = px.scatter(comp.reset_index(), x="Recall", y="Precision", size="F1", color="Model", text="Model",
                             color_discrete_sequence=PALETTE)
            fig.update_traces(textposition="top center")
            fig.update_layout(showlegend=False)
            show(style(fig, "Precision against recall (bubble size is F1)", 340))
        with st.expander("Advantages and limitations of each model"):
            st.dataframe(comp[["Advantages", "Limitations"]])

        if tune is not None:
            st.markdown('<div class="section-title">Hyperparameter tuning</div>', unsafe_allow_html=True)
            long = tune[["Baseline F1", "Tuned F1", "Baseline Recall", "Tuned Recall"]].reset_index().melt(
                id_vars="Model", var_name="Measure", value_name="Score")
            fig = px.bar(long, x="Model", y="Score", color="Measure", barmode="group",
                         color_discrete_sequence=["#94A3B8", NAVY, "#F4A261", CORAL])
            fig.update_yaxes(range=[0, 1])
            show(style(fig, "Before and after tuning"))
            st.dataframe(tune[["Search", "Best Parameters", "Baseline F1", "Tuned F1", "Baseline Recall", "Tuned Recall"]])

# ------------------------------------------------------------------- predict
with tab_predict:
    st.markdown('<div class="section-title">Estimate the churn risk of a customer</div>', unsafe_allow_html=True)
    bundle = train_models()
    model_name = st.radio("Model", list(bundle["models"]), horizontal=True,
                          help="These are the tuned models, using the best settings found in the notebook.")
    m = bundle["metrics"][model_name]
    st.caption(f"{model_name} on the test set: F1 {m['F1']:.3f}, recall {m['Recall']:.3f}, precision {m['Precision']:.3f}, "
               f"ROC-AUC {m['ROC-AUC']:.3f}.")

    with st.form("customer"):
        a, b, c = st.columns(3)
        gender = a.selectbox("Gender", ["Female", "Male"])
        senior = b.selectbox("Senior citizen", ["No", "Yes"])
        partner = c.selectbox("Has a partner", ["No", "Yes"])
        dependents = a.selectbox("Has dependents", ["No", "Yes"])
        tenure = b.slider("Tenure (months)", 0, 72, 12)
        contract = c.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        phone = a.selectbox("Phone service", ["Yes", "No"])
        lines = b.selectbox("Multiple lines (needs phone service)", ["No", "Yes"])
        internet = c.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        st.caption("Add-on services below only count when the customer has internet service.")
        addons = {}
        cols = st.columns(3)
        for i, col in enumerate(INTERNET_COLS):
            addons[col] = cols[i % 3].selectbox(col, ["No", "Yes"], key=f"addon_{col}")
        d, e, f2 = st.columns(3)
        paperless = d.selectbox("Paperless billing", ["Yes", "No"])
        payment = e.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = f2.number_input("Monthly charges", 0.0, 200.0, 70.0, step=1.0)
        submitted = st.form_submit_button("Estimate churn risk")

    if submitted:
        customer = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": lines if phone == "Yes" else "No",
            "InternetService": internet, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": round(tenure * monthly, 2),
            **{col: (addons[col] if internet != "No" else "No") for col in INTERNET_COLS},
        }
        prob, x_row = predict_customer(bundle, model_name, customer)
        level, color = (("Low", "#D8F0EC") if prob < 0.3 else ("Medium", "#FBEFC9") if prob < 0.6 else ("High", "#F9D9CF"))
        left, right = st.columns([1, 1])
        with left:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY},
                       "steps": [{"range": [0, 30], "color": "#D8F0EC"}, {"range": [30, 60], "color": "#FBEFC9"},
                                 {"range": [60, 100], "color": "#F9D9CF"}]}))
            gauge.update_layout(height=280, margin=dict(l=30, r=30, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
            show(gauge)
        with right:
            st.markdown(f'<div class="result" style="background:{color}"><b>{level} churn risk.</b> The {model_name} model '
                        f'gives this customer a {prob * 100:.1f}% chance of leaving, compared with {churn_rate:.1f}% '
                        f'for the average customer.</div>', unsafe_allow_html=True)
            if model_name == "Logistic Regression":
                model = bundle["models"][model_name]
                contrib = pd.Series(model.coef_[0] * x_row.iloc[0].values, index=bundle["columns"])
                top = pd.concat([contrib.nlargest(4), contrib.nsmallest(4)]).sort_values()
                fig = px.bar(top, orientation="h", color=top.values > 0,
                             color_discrete_map={True: CORAL, False: TEAL}, labels={"value": "Effect on risk", "index": ""})
                fig.update_layout(showlegend=False)
                show(style(fig, "What pushes the risk up (red) or down (green)", 330))
            else:
                st.caption("A per-customer explanation is shown for Logistic Regression, whose weights can be read directly.")
        st.caption("This is a model estimate from past customers, not a certainty. Use it to rank who to contact first.")

# -------------------------------------------------------------------- explore
with tab_explore:
    st.markdown('<div class="section-title">Churn rate by any customer detail</div>', unsafe_allow_html=True)
    cat_cols = [c for c in raw.columns if raw[c].dtype != "float64" and c not in ("customerID", "Churn", "tenure")
                and raw[c].nunique() <= 6]
    feature = st.selectbox("Choose a detail", cat_cols, index=cat_cols.index("Contract") if "Contract" in cat_cols else 0)
    g = raw.assign(churned=(raw["Churn"] == "Yes")).groupby(feature)["churned"].agg(["mean", "count"]).reset_index()
    g["Churn rate (%)"] = g["mean"] * 100
    fig = px.bar(g.sort_values("Churn rate (%)", ascending=False), x=feature, y="Churn rate (%)", custom_data=["count"],
                 color_discrete_sequence=[CORAL])
    fig.update_traces(hovertemplate="%{x}<br>Churn rate: %{y:.1f}%<br>Customers: %{customdata[0]:,}<extra></extra>")
    show(style(fig, f"Churn rate by {feature}"))

    num = st.selectbox("Compare a number", ["tenure", "MonthlyCharges"])
    fig = px.box(raw.assign(Status=raw["Churn"].map({"Yes": "Churned", "No": "Stayed"})), x="Status", y=num, color="Status",
                 color_discrete_map=STATUS_COLORS)
    fig.update_layout(showlegend=False)
    show(style(fig, f"{num} for customers who stayed and who churned", 360))

    with st.expander("Preview the data"):
        st.dataframe(raw.head(100))

st.caption("Data: Telco Customer Churn (Kaggle). Built with Streamlit, scikit-learn, XGBoost and Plotly for the Devixo Solutions AI/ML Internship, Task 02.")
