"""
Builds the Task 02 report (PDF) and README.md from your own results.

Run it from the repository root after the notebook's outputs are in place:

    images/    the charts saved by the notebook (and your screenshots)
    results/   dataset_summary.json, model_comparison.csv, tuning_results.csv, regression_results.csv

    pip install reportlab pandas pillow
    python report/build_report.py

It writes report/Task_02_Report.pdf and README.md. Every number comes from the result files.
A screenshot that is missing shows as a dashed box in the PDF, and is left out of the README.
"""
import datetime
import io
import json
import os
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Flowable, Frame, Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

# ----------------------------------------------------------------- settings
STUDENT = "Arooj Abbas"
DOMAIN = "AI/ML"
DATE = datetime.date.today().strftime("%d %B %Y")
REPO_NAME = "telco-customer-churn-prediction"
REPO = f"https://github.com/Naughty000/{REPO_NAME}"
NOTEBOOK_FILE = "telco_churn_model_comparison.ipynb"
LIVE_APP = ""  # paste your Streamlit link here after deploying, for example https://your-name.streamlit.app
VIDEO_URL = ""  # paste the github.com/user-attachments/assets/... link of your demo video here (optional)
REPORT_VIEW_URL = ""  # where readers can view the PDF in the browser: your Google Drive file link or GitHub Pages link
DATASET_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
IMAGE_DIR = os.path.join(ROOT, "images")
RESULT_DIR = os.path.join(ROOT, "results")
PDF_FILE = os.path.join(HERE, "Task_02_Report.pdf")
README_FILE = os.path.join(ROOT, "README.md")

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#EEF2F7")
GREY = colors.HexColor("#666666")

CODE_SHOTS = [
    ("code_preprocessing.png", "Part 1: loading, cleaning, encoding, splitting and scaling"),
    ("code_models.png", "Part 2: defining and training the six models"),
    ("code_evaluation.png", "Part 3: evaluation metrics and confusion matrices"),
    ("code_tuning.png", "Bonus: GridSearchCV and RandomizedSearchCV"),
]
APP_SHOTS = [
    ("app_overview.png", "Dashboard: overview"),
    ("app_model_comparison.png", "Dashboard: model comparison"),
    ("app_predict.png", "Dashboard: churn risk estimator"),
    ("app_explore.png", "Dashboard: explore the data"),
]
OUTPUT_SHOTS = [
    ("output_missing_values.png", "Blank TotalCharges values found and handled"),
    ("output_results_table.png", "Evaluation metrics for all six models"),
    ("output_comparison_table.png", "Model comparison table with advantages and limitations"),
    ("output_tuning_table.png", "Results of hyperparameter tuning"),
]

# ------------------------------------------------------------- load results
def need(path):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}. Run the notebook first and copy its images/ and results/ folders into the repository.")
    return path

summary = json.load(open(need(os.path.join(RESULT_DIR, "dataset_summary.json"))))
comp = pd.read_csv(need(os.path.join(RESULT_DIR, "model_comparison.csv")), index_col="Model")
tune = pd.read_csv(need(os.path.join(RESULT_DIR, "tuning_results.csv")), index_col="Model")
reg_path = os.path.join(RESULT_DIR, "regression_results.csv")
reg = pd.read_csv(reg_path, index_col="Model") if os.path.exists(reg_path) else None


def f3(v):
    return f"{v:.3f}"


def dup_sentence():
    found, same = summary["duplicates_found"], summary["same_details_kept"]
    first = (f"{found} duplicate customer records were found and removed." if found
             else "No duplicate customer records were found.")
    second = (f"{same} customers with identical details but different IDs were kept, because different customers "
              f"can share the same plan." if same else "")
    return (first + " " + second).strip()


# --------------------------------------------------------- derived statements
best_f1 = comp["F1"].idxmax()
best_auc = comp["ROC-AUC"].idxmax()
fastest = comp["Training Time (s)"].idxmin()
slowest = comp["Training Time (s)"].idxmax()
ordered = comp["F1"].sort_values(ascending=False)
gap_top2 = ordered.iloc[0] - ordered.iloc[1]
acc_recall_gap = (comp["Accuracy"] - comp["Recall"]).mean() * 100
best_tuned = tune["Tuned F1"].idxmax()
best_tuned_recall = tune["Tuned Recall"].idxmax()

WHY = {
    "Logistic Regression": ("Most of the features relate to churn in a fairly direct way (short tenure, month-to-month "
                            "contracts and higher charges all push the odds up), and a simple model with few settings "
                            "generalises well. The more complex models had little extra to learn and can start to fit noise."),
    "Decision Tree": ("A single shallow tree turns the strongest patterns, such as contract type and tenure, into clear "
                      "rules. Limiting its depth stopped it from memorising the training data."),
    "Random Forest": ("It averages many trees, so it captures interactions between features (for example contract type "
                      "together with tenure) while staying more stable than a single tree."),
    "KNN": ("Customers with similar plans and tenure behave alike, so looking at the closest customers works reasonably "
            "well once the features are scaled."),
    "SVM": ("The RBF kernel can draw a curved boundary between churners and non-churners, which suits scaled data with "
            "a mix of numeric and encoded columns."),
    "XGBoost": ("It builds trees one after another, each correcting the mistakes of the last, which lets it pick up "
                "interactions and subtle patterns that a single model misses."),
}

t_gain = tune.loc[best_tuned, "Tuned F1"] - tune.loc[best_tuned, "Baseline F1"]
r_gain = tune.loc[best_tuned, "Tuned Recall"] - tune.loc[best_tuned, "Baseline Recall"]
p_change = tune.loc[best_tuned, "Tuned Precision"] - tune.loc[best_tuned, "Baseline Precision"]

conclusion = [
    (f"I trained six classification models on the Telco Customer Churn data: Logistic Regression, Decision Tree, "
     f"Random Forest, KNN, SVM and XGBoost. On the test set, <b>{best_f1}</b> had the best F1 score ({f3(comp.loc[best_f1, 'F1'])}), "
     f"with precision {f3(comp.loc[best_f1, 'Precision'])} and recall {f3(comp.loc[best_f1, 'Recall'])}. "
     f"{best_auc} had the best ROC-AUC ({f3(comp.loc[best_auc, 'ROC-AUC'])}). "
     f"{fastest} trained fastest ({comp.loc[fastest, 'Training Time (s)']:.2f} s) and {slowest} slowest "
     f"({comp.loc[slowest, 'Training Time (s)']:.2f} s)."),
    (f"<b>Why {best_f1} came out ahead.</b> {WHY[best_f1]} "
     + (f"The lead is small, though: the second-best model is only {gap_top2:.3f} F1 points behind, so the models are "
        "close and the choice also depends on speed and how easy the model is to explain."
        if gap_top2 < 0.02 else
        f"The lead is clear: the second-best model is {gap_top2:.3f} F1 points behind.")),
    (f"<b>Accuracy is misleading here.</b> Only about {summary['churn_rate_pct']}% of customers churn, so every model "
     f"reached a high accuracy, but recall averaged {acc_recall_gap:.0f} percentage points lower than accuracy: "
     f"the untuned models miss many of the customers who actually leave. That is why I judged the models mainly on F1 and recall."),
    (("<b>Tuning helped.</b>" if t_gain > 0 else "<b>Tuning made little difference to F1.</b>") +
     f" After a cross-validated search, the tuned {best_tuned} reached an F1 of "
     f"{f3(tune.loc[best_tuned, 'Tuned F1'])} ({t_gain:+.3f}) and a recall of {f3(tune.loc[best_tuned, 'Tuned Recall'])} "
     f"({r_gain:+.3f}), while precision changed by {p_change:+.3f}. The searches favoured settings that give churners more "
     f"weight, which catches more of them at the cost of more false alarms."
     + (f" Tuning also changed the ranking: the baseline winner, {best_f1}, was overtaken by the tuned {best_tuned}."
        if best_tuned != best_f1 else "")),
    (f"<b>Recommendation.</b> If the goal is to find customers who are about to leave so they can be offered a retention deal, "
     f"I would use the tuned {best_tuned}, because it has the best F1 after tuning ({f3(tune.loc[best_tuned, 'Tuned F1'])}), "
     f"which balances catching churners against false alarms. "
     + (f"The tuned {best_tuned_recall} has the highest recall ({f3(tune.loc[best_tuned_recall, 'Tuned Recall'])}), so it would be "
        f"the better pick if missing a churner costs much more than a wasted offer. "
        if best_tuned_recall != best_tuned else
        "It also has the highest recall of the three tuned models. ")
     + f"The result should be treated as a ranking tool, not a guarantee: the models were tested on one split of one dataset, and "
     f"a next step would be to try a different threshold or cost-sensitive learning once the cost of a missed churner is known."),
]

reg_note = ("Both models score close to 1 because the monthly price is mostly set by which services a customer has, "
            "so this target is easy to predict. It is shown to demonstrate the regression metrics, not as a finding about churn."
            if reg is not None and reg["R2"].max() > 0.95 else "")

# ------------------------------------------------------------------- styles
ss = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5, leading=15,
                      alignment=TA_JUSTIFY, spaceAfter=7)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, textColor=NAVY,
                    spaceBefore=14, spaceAfter=8, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=NAVY,
                    spaceBefore=8, spaceAfter=5, keepWithNext=1)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=9, leading=12, textColor=GREY, alignment=TA_CENTER, spaceAfter=12)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.5, leading=11, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("CellB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
BUL = ParagraphStyle("Bul", parent=BODY, leftIndent=14, bulletIndent=2, spaceAfter=4)
TOCP = ParagraphStyle("TOC", parent=BODY, fontSize=10.5, leading=17, alignment=0, spaceAfter=0)


class Placeholder(Flowable):
    def __init__(self, label, width=15.5 * cm, height=5 * cm):
        super().__init__()
        self.label, self.width, self.height = label, width, height

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setStrokeColor(colors.HexColor("#999999"))
        c.setDash(4, 3)
        c.setFillColor(colors.HexColor("#FAFAFA"))
        c.rect(0, 0, self.width, self.height, fill=1, stroke=1)
        c.setFillColor(GREY)
        c.setFont("Helvetica", 10)
        c.drawCentredString(self.width / 2, self.height / 2 + 4, "Screenshot goes here")
        c.setFont("Helvetica-Oblique", 9)
        c.drawCentredString(self.width / 2, self.height / 2 - 10, self.label)


def find_image(filename):
    if not os.path.isdir(IMAGE_DIR):
        return None
    for name in os.listdir(IMAGE_DIR):
        if name.lower() == filename.lower():
            return os.path.join(IMAGE_DIR, name)
    return None


def compressed(path, max_px=1400, quality=84):
    img = PILImage.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        bg = PILImage.new("RGB", img.size, "white")
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    if img.width > max_px:
        img = img.resize((max_px, round(img.height * max_px / img.width)), PILImage.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    return buf, img.width, img.height


def shot(filename, caption, max_w=15.5 * cm, max_h=9.5 * cm, ph_h=5 * cm, placeholder=True):
    path = find_image(filename)
    if path:
        buf, iw, ih = compressed(path)
        scale = min(max_w / iw, max_h / ih)
        item = Image(buf, width=iw * scale, height=ih * scale)
    elif placeholder:
        item = Placeholder(filename, max_w, ph_h)
    else:
        return None
    return KeepTogether([item, Spacer(1, 3), Paragraph(caption, CAP)])


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="-") for t in items]


def table(data, widths, header=True):
    rows = [[Paragraph(escape(str(c)) if not str(c).startswith("<") else str(c), CELLB if (header and i == 0) else CELL)
             for c in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
        style += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(style))
    return [t, Spacer(1, 8)]


def title_page(canvas, doc):
    w, h = A4
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 9 * cm, w, 9 * cm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 30)
    canvas.drawCentredString(w / 2, h - 4.2 * cm, "Devixo Solutions")
    canvas.setFont("Helvetica", 16)
    canvas.drawCentredString(w / 2, h - 5.6 * cm, "AI/ML Internship Program")
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawCentredString(w / 2, h - 7.4 * cm, "Task 02")
    canvas.restoreState()


def body_page(canvas, doc):
    w, h = A4
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CCCCCC"))
    canvas.line(2.2 * cm, 1.7 * cm, w - 2.2 * cm, 1.7 * cm)
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(GREY)
    canvas.drawString(2.2 * cm, 1.2 * cm, f"Task 02 | Build and Compare Machine Learning Models | {STUDENT}")
    canvas.drawRightString(w - 2.2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


class Doc(BaseDocTemplate):
    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name == "H1":
            self.notify("TOCEntry", (0, fl.getPlainText(), self.page))


# ---------------------------------------------------------------- PDF report
def build_pdf():
    doc = Doc(PDF_FILE, pagesize=A4, leftMargin=2.0 * cm, rightMargin=2.0 * cm, topMargin=2.0 * cm,
              bottomMargin=2.4 * cm, title="Task 02 Report: Build and Compare Machine Learning Models",
              author=STUDENT, subject="Devixo Solutions AI/ML Internship, Task 02")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
    doc.addPageTemplates([PageTemplate(id="title", frames=[frame], onPage=title_page),
                          PageTemplate(id="body", frames=[frame], onPage=body_page)])
    W = doc.width
    s = []

    s += [Spacer(1, 7.2 * cm),
          P("<font size=22 color='#1F3A5F'><b>Build and Compare<br/>Machine Learning Models</b></font>",
            ParagraphStyle("t", parent=BODY, alignment=TA_CENTER, leading=28)),
          Spacer(1, 0.4 * cm),
          P("<font size=13 color='#666666'>Telco Customer Churn Prediction</font>",
            ParagraphStyle("t2", parent=BODY, alignment=TA_CENTER)),
          Spacer(1, 2.2 * cm)]
    cover = Table([[Paragraph(f"<b>{a}</b>", CELL), Paragraph(b, CELL)] for a, b in
                   [("Student Name", STUDENT), ("Internship Domain", DOMAIN), ("Submission Date", DATE)]],
                  colWidths=[5 * cm, 8 * cm])
    cover.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                               ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    cover.hAlign = "CENTER"
    s += [cover, NextPageTemplate("body"), PageBreak()]

    s.append(P("Contents", ParagraphStyle("TOCTitle", parent=H1)))
    toc = TableOfContents()
    toc.levelStyles = [TOCP]
    s += [toc, PageBreak()]

    s.append(P("1. Introduction", H1))
    s.append(P("This report covers Task 02 of the Devixo Solutions AI/ML Internship Program: build several machine "
               "learning models for one real prediction problem, evaluate them with suitable metrics, and compare them. "
               "I chose customer churn in a telecom company, which means predicting whether a customer will leave. "
               "Finding likely leavers early lets a company offer them a better deal before they go."))
    s.append(P("2. Objective", H1))
    s += bullets([
        "Prepare a real dataset for machine learning: missing values, duplicates, encoding, scaling and a train/test split.",
        "Train at least three different algorithms and evaluate each with appropriate metrics.",
        "Compare the models on performance, training time, advantages and limitations, and recommend one.",
        "Improve the best models with hyperparameter tuning (bonus).",
    ])

    s.append(P("3. Dataset", H1))
    s.append(P(f"<b>Name:</b> Telco Customer Churn. <b>Source:</b> Kaggle ({DATASET_URL}), a sample dataset from IBM. "
               "Each row is one customer of a telecom company, with the services they use, their contract and billing "
               "details, their tenure and monthly charges, and whether they left (Churn)."))
    s += table([
        ["Item", "Value"],
        ["Rows in the raw file", f"{summary['raw_rows']:,}"],
        ["Columns in the raw file", str(summary["raw_cols"])],
        ["Customers who churned", f"{summary['churn_rate_pct']}%"],
        ["Rows after cleaning", f"{summary['rows_after_cleaning']:,}"],
        ["Features after encoding", str(summary["features_after_encoding"])],
        ["Training rows / testing rows", f"{summary['train_rows']:,} / {summary['test_rows']:,}"],
    ], [7 * cm, 6 * cm])
    s.append(shot("class_balance.png", "Figure 1. Customers who stayed and who churned", max_h=7 * cm, placeholder=False) or Spacer(1, 1))

    s.append(P("4. Part 1: Data Preprocessing", H1))
    s += table([
        ["Step", "What I did", "Why"],
        ["Load", f"Read the CSV with pandas ({summary['raw_rows']:,} rows, {summary['raw_cols']} columns)", "Starting point"],
        ["Missing values", f"TotalCharges was stored as text, with {summary['blank_total_charges']} blank entries. "
                           f"I converted the column to numbers and filled the blanks with {summary['blank_fill_method']}",
         "isnull() finds nothing because blanks are spaces; the conversion exposes them"],
        ["Duplicates", dup_sentence(), "Different customers can share the same plan and charges"],
        ["Drop ID", "Removed customerID", "An identifier says nothing about churn and could be memorised"],
        ["Tidy labels", "Merged 'No internet service' and 'No phone service' into 'No'", "They repeat information held in other columns"],
        ["Feature engineering", "Added num_services (extra services per customer) and avg_monthly_spend (total charges / tenure)", "Summarise behaviour in one number each"],
        ["Encoding", f"{summary['binary_columns']} binary columns mapped to 0/1; {', '.join(summary['one_hot_columns'])} one-hot encoded; Churn: Yes = 1, No = 0", "Models need numbers"],
        ["Split", f"80/20 split, stratified on Churn, random_state 42 ({summary['train_rows']:,} train, {summary['test_rows']:,} test)", "Keeps the churn share equal in both sets"],
        ["Scaling", "StandardScaler on tenure, MonthlyCharges, TotalCharges, avg_monthly_spend and num_services, fitted on the training set only", "Distance- and margin-based models need comparable scales; fitting on training data avoids leakage"],
    ], [2.6 * cm, 8.2 * cm, 6.2 * cm])
    for f, c in [("eda_churn_by_contract.png", "Figure 2. Churn rate by contract type"),
                 ("eda_tenure_by_churn.png", "Figure 3. Tenure of customers who stayed and who churned"),
                 ("eda_correlation.png", "Figure 4. Correlation heatmap of key numeric features")]:
        item = shot(f, c, max_h=7.5 * cm, placeholder=False)
        if item:
            s.append(item)

    s.append(P("5. Part 2: Model Development", H1))
    s.append(P("Six algorithms were trained on the same scaled training data. The settings are sensible defaults, "
               "not tuned yet."))
    s += table([
        ["Model", "How it works", "Main settings"],
        ["Logistic Regression", "Weighs each feature and turns the total into a probability", "max_iter 1000"],
        ["Decision Tree", "A series of yes/no questions", "max_depth 5"],
        ["Random Forest", "Many trees vote", "200 trees"],
        ["KNN", "Looks at the most similar customers", "15 neighbours"],
        ["SVM", "Finds the best boundary between the groups", "RBF kernel"],
        ["XGBoost", "Trees built one after another, each fixing the last one's errors", "200 trees, depth 4, learning rate 0.1"],
    ], [3.6 * cm, 9.0 * cm, 4.4 * cm])

    s.append(P("6. Part 3: Model Evaluation", H1))
    s.append(P("Accuracy is the share of correct predictions. Precision is how many predicted churners really left. "
               "Recall is how many real churners were caught. F1 balances precision and recall, and ROC-AUC measures how "
               "well the model ranks churners above non-churners. CV F1 is the average F1 over five cross-validation "
               "folds on the training set. MAE, MSE, RMSE and R2 are regression metrics, so they do not apply to this "
               "yes/no target; they are shown in an extra experiment below."))
    m = comp.sort_values("F1", ascending=False)
    s += table([["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV F1"]] +
               [[n, f3(r["Accuracy"]), f3(r["Precision"]), f3(r["Recall"]), f3(r["F1"]), f3(r["ROC-AUC"]), f3(r["CV F1 (5-fold)"])]
                for n, r in m.iterrows()],
               [3.8 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm])
    for f, c in [("confusion_matrices.png", "Figure 5. Confusion matrices of the six models on the test set"),
                 ("roc_curves.png", "Figure 6. ROC curves")]:
        item = shot(f, c, max_h=10.5 * cm, placeholder=False)
        if item:
            s.append(item)
    if reg is not None:
        s.append(P("Extra: regression metrics", H2))
        s.append(P("To cover Linear Regression and the regression metrics, I predicted MonthlyCharges, a numeric target, "
                   "from the other customer details (excluding Churn, TotalCharges and avg_monthly_spend, which would leak the answer). " + reg_note))
        s += table([["Model", "MAE", "MSE", "RMSE", "R2", "Training time (s)"]] +
                   [[n, f3(r["MAE"]), f3(r["MSE"]), f3(r["RMSE"]), f3(r["R2"]), f"{r['Training Time (s)']:.3f}"]
                    for n, r in reg.iterrows()], [4.6 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.8 * cm])

    s.append(P("7. Part 4: Model Comparison", H1))
    s += table([["Model", "Training time (s)", "Prediction time (s)", "Accuracy", "F1", "ROC-AUC"]] +
               [[n, f"{r['Training Time (s)']:.3f}", f"{r['Prediction Time (s)']:.3f}", f3(r["Accuracy"]), f3(r["F1"]), f3(r["ROC-AUC"])]
                for n, r in m.iterrows()], [3.8 * cm, 3.0 * cm, 3.2 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm])
    s += table([["Model", "Advantages", "Limitations"]] +
               [[n, r["Advantages"], r["Limitations"]] for n, r in m.iterrows()], [3.2 * cm, 6.9 * cm, 6.9 * cm])
    for f, c in [("metric_comparison.png", "Figure 7. Accuracy, precision, recall and F1 for each model"),
                 ("training_time.png", "Figure 8. Training time by model"),
                 ("feature_importance.png", "Figure 9. The ten most important features in the Random Forest")]:
        item = shot(f, c, max_h=8 * cm, placeholder=False)
        if item:
            s.append(item)

    s.append(P("8. Part 5: Conclusion", H1))
    for para in conclusion:
        s.append(P(para))

    s.append(P("9. Bonus: Hyperparameter Tuning", H1))
    s.append(P("Logistic Regression was tuned with GridSearchCV. Random Forest and XGBoost were tuned with "
               "RandomizedSearchCV (15 random combinations each). All three used 5-fold cross-validation and F1 as the "
               "score, because the classes are imbalanced."))
    s += table([["Model", "Search", "Baseline F1", "Tuned F1", "Baseline recall", "Tuned recall", "Tuned ROC-AUC"]] +
               [[n, r["Search"].replace("SearchCV", " search"), f3(r["Baseline F1"]), f3(r["Tuned F1"]),
                 f3(r["Baseline Recall"]), f3(r["Tuned Recall"]), f3(r["Tuned ROC-AUC"])] for n, r in tune.iterrows()],
               [3.4 * cm, 3.0 * cm, 2.1 * cm, 2.1 * cm, 2.2 * cm, 2.1 * cm, 2.1 * cm])
    s += table([["Model", "Best parameters found"]] + [[n, r["Best Parameters"]] for n, r in tune.iterrows()], [3.8 * cm, 13.2 * cm])
    for f, c in [("tuning_comparison.png", "Figure 10. F1 and recall before and after tuning"),
                 ("confusion_matrix_tuned.png", f"Figure 11. Confusion matrix of the tuned {best_tuned}")]:
        item = shot(f, c, max_h=8 * cm, placeholder=False)
        if item:
            s.append(item)

    dash_items = [shot(f, c, max_h=8.5 * cm, placeholder=False) for f, c in APP_SHOTS]
    dash_items = [d for d in dash_items if d]
    if LIVE_APP or dash_items:
        s.append(P("10. Interactive Dashboard (Extra)", H1))
        s.append(P("As an extra, I built a Streamlit dashboard (the app folder of the repository). It shows the dataset "
                   "overview, the model comparison and tuning results, a form that estimates the churn risk of a "
                   "customer with any of the three tuned models, and a page for exploring churn by customer detail."))
        if LIVE_APP:
            s.append(P(f"Live dashboard: <link href='{LIVE_APP}' color='#1F3A5F'>{LIVE_APP}</link>"))
        s += dash_items
    dash_no = 11 if (LIVE_APP or dash_items) else 10

    s.append(PageBreak())
    s.append(P(f"{dash_no}. Code and Output Screenshots", H1))
    s.append(P("Code", H2))
    for f, c in CODE_SHOTS:
        s.append(shot(f, c))
    s.append(P("Output", H2))
    for f, c in OUTPUT_SHOTS:
        s.append(shot(f, c))

    s.append(P(f"{dash_no + 1}. GitHub Repository Link", H1))
    s.append(P(f"<link href='{REPO}' color='#1F3A5F'>{REPO}</link>"))
    s.append(P("The repository contains the dataset, the notebook, the charts, the result tables, the dashboard and this report."))
    doc.multiBuild(s)
    print("Report written to", PDF_FILE)


# -------------------------------------------------------------------- README
def md_table(df, cols, fmt=None):
    head = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols)
    lines = [head]
    for n, r in df.iterrows():
        vals = [(fmt or {}).get(c, f3)(r[c]) if not isinstance(r[c], str) else r[c] for c in cols]
        lines.append(f"| {n} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def img_md(filename, alt, width=700):
    path = find_image(filename)
    if not path:
        return ""
    return f'<img src="images/{os.path.basename(path)}" width="{width}" alt="{alt}"><br>{alt}\n'


def gallery(pairs, width=440):
    """A two-column table of the images that exist. Returns an empty string when none do."""
    cells = []
    for filename, caption in pairs:
        path = find_image(filename)
        if path:
            cells.append(f'<td><img src="images/{os.path.basename(path)}" width="{width}"><br>{caption}</td>')
    if not cells:
        return ""
    rows = []
    for i in range(0, len(cells), 2):
        pair = cells[i:i + 2]
        if len(pair) == 1:
            pair[0] = pair[0].replace("<td>", '<td colspan="2">', 1)
        rows.append("<tr>\n" + "\n".join(pair) + "\n</tr>")
    return "<table>\n" + "\n".join(rows) + "\n</table>\n"


SHOT_CAPTIONS = dict(CODE_SHOTS + OUTPUT_SHOTS + APP_SHOTS)


def shots_for(*names):
    return gallery([(n, SHOT_CAPTIONS[n]) for n in names])


def dashboard_md():
    has_shots = any(find_image(f) for f, _ in APP_SHOTS)
    if not (LIVE_APP or VIDEO_URL or has_shots):
        return ""
    live = (f"Live dashboard: [open it here]({LIVE_APP}). Free apps go to sleep when nobody has used them for a while, "
            f"so the first load can take about 30 seconds.\n\n") if LIVE_APP else ""
    video = f"Demo video:\n\n{VIDEO_URL}\n\n" if VIDEO_URL else ""
    return f"""
## Dashboard

I also built a Streamlit dashboard in the `app` folder. It has four tabs: Overview, Model comparison, Predict churn and Explore the data. The comparison tab charts any metrics you pick and shows the tuning results. The Predict churn tab estimates the risk of a customer leaving with any of the three tuned models, from a form of customer details, and for Logistic Regression it also shows what pushes the risk up or down.

{live}{video}{gallery(APP_SHOTS, 440)}"""


def build_readme():
    plain_conclusion = [c.replace("<b>", "").replace("</b>", "") for c in conclusion]
    m = comp.sort_values("F1", ascending=False)
    report_blob = REPORT_VIEW_URL or f"{REPO}/blob/main/report/Task_02_Report.pdf"
    report_raw = f"{REPO}/raw/main/report/Task_02_Report.pdf"
    colab = f"https://colab.research.google.com/github/Naughty000/{REPO_NAME}/blob/main/notebook/{NOTEBOOK_FILE}"

    has_dashboard = bool(dashboard_md())
    sections = ["Why this dataset", "The data", "Preprocessing", "Models", "Results",
                "Hyperparameter tuning (bonus)", "Conclusion"]
    if reg is not None:
        sections.append("Extra: regression metrics")
    if has_dashboard:
        sections.append("Dashboard")
    sections += ["Limits and next steps", "Running it", "What is in the repository"]
    anchor = lambda s: s.lower().replace(":", "").replace("(", "").replace(")", "").replace(" ", "-")
    contents = "\n".join(f"{i}. [{s}](#{anchor(s)})" for i, s in enumerate(sections, 1))

    top_links = [f"Notebook: [notebook/{NOTEBOOK_FILE}](notebook/{NOTEBOOK_FILE}) (you can also [open it in Colab]({colab}))",
                 f"Report: [view online]({report_blob}) | [download PDF]({report_raw})"]
    if LIVE_APP:
        top_links.append(f"Live dashboard: [{LIVE_APP.replace('https://', '').rstrip('/')}]({LIVE_APP})")
    if VIDEO_URL:
        top_links.append("Dashboard demo video: [watch it below](#dashboard)")

    glance = [("Problem", "Predict whether a telecom customer will churn (leave), a classification task"),
              ("Dataset", f"Telco Customer Churn from [Kaggle]({DATASET_URL}), {summary['raw_rows']:,} customers, {summary['raw_cols']} columns"),
              ("Churn rate", f"{summary['churn_rate_pct']}%"),
              ("Models", "Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost"),
              ("Best model (F1)", f"{best_f1}, F1 {f3(comp.loc[best_f1, 'F1'])}"),
              ("After tuning", f"{best_tuned}, F1 {f3(tune.loc[best_tuned, 'Tuned F1'])}, recall {f3(tune.loc[best_tuned, 'Tuned Recall'])}"),
              ("Dashboard", "Streamlit app with a churn-risk estimator" + (", deployed online" if LIVE_APP else "")),
              ("Tools", "Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly, Streamlit")]
    glance_md = "| | |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in glance)

    text = f"""# Telco Customer Churn Prediction: Comparing Machine Learning Models

This is my submission for Task 02 of the Devixo Solutions AI/ML Internship Program. I trained six models to predict which telecom customers will leave, compared them fairly, and tuned the best ones.

""" + "\n".join(top_links) + f"""

## At a glance

{glance_md}

## Contents

{contents}

## Why this dataset

I chose Telco Customer Churn from Kaggle ([link]({DATASET_URL})), a sample dataset published by IBM. It has {summary['raw_rows']:,} customers, well past the 1,000-record minimum, and it suits the task for three reasons. `TotalCharges` is stored as text and hides {summary['blank_total_charges']} blank values that `isnull()` cannot see. Most columns are categories that need encoding. And only {summary['churn_rate_pct']}% of customers churn, so the classes are imbalanced, which is the situation where accuracy alone misleads and precision, recall and F1 matter.

## The data

Each row is one customer, with the services they use, their contract and billing details, their tenure and monthly charges, and a `Churn` column that says whether they left.

<details>
<summary>Main columns</summary>

| Column | Meaning |
|---|---|
| gender, SeniorCitizen, Partner, Dependents | Customer profile |
| tenure | Months with the company |
| PhoneService, MultipleLines | Phone services |
| InternetService | DSL, Fiber optic or No |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | Internet add-ons |
| Contract | Month-to-month, One year or Two year |
| PaperlessBilling, PaymentMethod | Billing details |
| MonthlyCharges, TotalCharges | What the customer pays |
| Churn | Yes if the customer left (the target) |
| num_services, avg_monthly_spend | Added by me during preprocessing |

</details>

{img_md('class_balance.png', 'Customers who stayed and customers who churned', 520)}
## Preprocessing

- `TotalCharges` had {summary['blank_total_charges']} blank entries. I converted the column to numbers and filled the blanks with {summary['blank_fill_method']}.
- {dup_sentence()}
- I dropped `customerID`, merged "No internet service" and "No phone service" into "No", and added two features: `num_services` and `avg_monthly_spend`.
- Binary columns became 0 and 1, and `{"`, `".join(summary['one_hot_columns'])}` were one-hot encoded. That gives {summary['features_after_encoding']} features.
- The data was split 80/20 (stratified), and the numeric columns were scaled with a scaler fitted on the training set only, to avoid leaking information from the test set.

{shots_for('code_preprocessing.png', 'output_missing_values.png')}
{gallery([('eda_churn_by_contract.png', 'Churn rate by contract type'), ('eda_tenure_by_churn.png', 'Tenure of customers who stayed and who churned')])}
## Models

Six models were trained on the same scaled training data, with sensible settings and no tuning yet.

| Model | Main setting |
|---|---|
| Logistic Regression | `max_iter=1000` |
| Decision Tree | `max_depth=5` |
| Random Forest | 200 trees |
| KNN | 15 neighbours |
| SVM | RBF kernel |
| XGBoost | 200 trees, depth 4, learning rate 0.1 |

{shots_for('code_models.png')}
## Results

All six models were evaluated on the same test set ({summary['test_rows']:,} customers).

{md_table(m, ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'CV F1 (5-fold)'])}

{shots_for('code_evaluation.png', 'output_results_table.png')}
{img_md('metric_comparison.png', 'Accuracy, precision, recall and F1 for each model', 700)}
{img_md('confusion_matrices.png', 'Confusion matrices on the test set', 760)}
{img_md('roc_curves.png', 'ROC curves', 520)}
### Comparison with training time, advantages and limitations

| Model | Training time (s) | F1 | Advantages | Limitations |
|---|---|---|---|---|
""" + "\n".join(f"| {n} | {r['Training Time (s)']:.3f} | {f3(r['F1'])} | {r['Advantages']} | {r['Limitations']} |" for n, r in m.iterrows()) + f"""

{shots_for('output_comparison_table.png')}
{gallery([('training_time.png', 'Training time by model'), ('feature_importance.png', 'Top 10 features in the Random Forest')])}
## Hyperparameter tuning (bonus)

Logistic Regression was tuned with `GridSearchCV`. Random Forest and XGBoost were tuned with `RandomizedSearchCV`. All used 5-fold cross-validation and F1 as the score.

| Model | Baseline F1 | Tuned F1 | Baseline recall | Tuned recall | Best parameters |
|---|---|---|---|---|---|
""" + "\n".join(f"| {n} | {f3(r['Baseline F1'])} | {f3(r['Tuned F1'])} | {f3(r['Baseline Recall'])} | {f3(r['Tuned Recall'])} | `{r['Best Parameters']}` |" for n, r in tune.iterrows()) + f"""

{shots_for('code_tuning.png', 'output_tuning_table.png')}
{gallery([('tuning_comparison.png', 'F1 and recall before and after tuning'), ('confusion_matrix_tuned.png', f'Confusion matrix of the tuned {best_tuned}')])}
## Conclusion

{chr(10).join(chr(10) + p for p in plain_conclusion).strip()}
"""
    if reg is not None:
        text += f"""
## Extra: regression metrics

The dataset's target is a yes/no label, so MAE, MSE, RMSE and R2 do not apply to the main task. To show them, I also predicted `MonthlyCharges` with two regression models.

{md_table(reg, ['MAE', 'MSE', 'RMSE', 'R2'])}

{reg_note}
"""
    text += dashboard_md()
    text += f"""
## Limits and next steps

- All results come from one 80/20 split of one dataset. Cross-validation on the training set points the same way, but a different split could reorder models that are close.
- The dataset is a sample published by IBM, so these results show how the methods behave on this data and may not carry over to a real telecom company.
- The models are judged at the default 0.5 cut-off. A natural next step is to choose the cut-off from the real cost of missing a churner against the cost of a retention offer.
- A model estimate is a way to rank customers, not a certainty about any single person.
- Feature importance shows which columns the model relied on. It does not prove that changing them would stop customers leaving.

## Running it

To use the notebook, open it in Colab with the link at the top and run the cells in order. It saves the charts to `images/` and the result tables to `results/`. If the dataset is not found, upload `dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv` in the Colab file panel.

To run everything on your own machine:

```bash
git clone {REPO}.git
cd {REPO_NAME}
pip install -r requirements.txt
jupyter notebook notebook/{NOTEBOOK_FILE}
```

For the dashboard, """ + (f"you can use the hosted version at {LIVE_APP} without installing anything, or " if LIVE_APP else "") + f"""run it yourself:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

It opens at http://localhost:8501 and reads the dataset and the files in `results/`.

## What is in the repository

```
{REPO_NAME}/
  app/         app.py and requirements.txt (Streamlit dashboard)
  dataset/     WA_Fn-UseC_-Telco-Customer-Churn.csv
  notebook/    {NOTEBOOK_FILE}
  images/      charts and screenshots
  results/     CSV and JSON result tables
  report/      Task_02_Report.pdf and build_report.py
  .streamlit/  config.toml (dashboard theme)
  requirements.txt
  README.md
```

Libraries used: pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly and Streamlit, all in Python 3.

## Author

Arooj Abbas, AI/ML internship at Devixo Solutions
GitHub: [Naughty000](https://github.com/Naughty000)
"""
    open(README_FILE, "w", encoding="utf-8").write(text)
    print("README written to", README_FILE)


if __name__ == "__main__":
    build_pdf()
    build_readme()
