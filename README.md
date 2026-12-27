# Telco Customer Churn Prediction: Comparing Machine Learning Models

This is my submission for Task 02 of the Devixo Solutions AI/ML Internship Program. I trained six models to predict which telecom customers will leave, compared them fairly, and tuned the best ones.

Notebook: [notebook/telco_churn_model_comparison.ipynb](notebook/telco_churn_model_comparison.ipynb) (you can also [open it in Colab](https://colab.research.google.com/github/Naughty000/telco-customer-churn-prediction/blob/main/notebook/telco_churn_model_comparison.ipynb))
Report: [view online](https://github.com/Naughty000/telco-customer-churn-prediction/blob/main/report/Task_02_Report.pdf) | [download PDF](https://github.com/Naughty000/telco-customer-churn-prediction/raw/main/report/Task_02_Report.pdf)
<!-- LIVE LINK: paste your Streamlit link, then delete this line and the line with the closing arrow.
Live dashboard: [your-app-name.streamlit.app](PASTE-YOUR-STREAMLIT-LINK-HERE)
END -->
<!-- VIDEO LINK: after you add the demo video in the Dashboard section, delete this line and the closing line.
Dashboard demo video: [watch it below](#dashboard)
END -->

## At a glance

| | |
|---|---|
| Problem | Predict whether a telecom customer will churn (leave), a classification task |
| Dataset | Telco Customer Churn from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7,043 customers, 21 columns |
| Churn rate | 26.5% |
| Models | Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost |
| Best model (F1) | Logistic Regression, F1 0.602 |
| After tuning | Random Forest, F1 0.635, recall 0.759 |
| Dashboard | Streamlit app with a churn-risk estimator |
| Tools | Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly, Streamlit |

## Contents

1. [Why this dataset](#why-this-dataset)
2. [The data](#the-data)
3. [Preprocessing](#preprocessing)
4. [Models](#models)
5. [Results](#results)
6. [Hyperparameter tuning (bonus)](#hyperparameter-tuning-bonus)
7. [Conclusion](#conclusion)
8. [Extra: regression metrics](#extra-regression-metrics)
9. [Dashboard](#dashboard)
10. [Limits and next steps](#limits-and-next-steps)
11. [Running it](#running-it)
12. [What is in the repository](#what-is-in-the-repository)

## Why this dataset

I chose Telco Customer Churn from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), a sample dataset published by IBM. It has 7,043 customers, well past the 1,000-record minimum, and it suits the task for three reasons. `TotalCharges` is stored as text and hides 11 blank values that `isnull()` cannot see. Most columns are categories that need encoding. And only 26.5% of customers churn, so the classes are imbalanced, which is the situation where accuracy alone misleads and precision, recall and F1 matter.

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

<img src="images/class_balance.png" width="520" alt="Customers who stayed and customers who churned"><br>Customers who stayed and customers who churned

## Preprocessing

- `TotalCharges` had 11 blank entries. I converted the column to numbers and filled the blanks with 0 (the customers have tenure 0, so nothing has been billed yet).
- No duplicate customer records were found. 22 customers with identical details but different IDs were kept, because different customers can share the same plan.
- I dropped `customerID`, merged "No internet service" and "No phone service" into "No", and added two features: `num_services` and `avg_monthly_spend`.
- Binary columns became 0 and 1, and `InternetService`, `Contract`, `PaymentMethod` were one-hot encoded. That gives 25 features.
- The data was split 80/20 (stratified), and the numeric columns were scaled with a scaler fitted on the training set only, to avoid leaking information from the test set.

<table>
<tr>
<td><img src="images/code_preprocessing.png" width="440"><br>Part 1: loading, cleaning, encoding, splitting and scaling</td>
<td><img src="images/output_missing_values.png" width="440"><br>Blank TotalCharges values found and handled</td>
</tr>
</table>

<table>
<tr>
<td><img src="images/eda_churn_by_contract.png" width="440"><br>Churn rate by contract type</td>
<td><img src="images/eda_tenure_by_churn.png" width="440"><br>Tenure of customers who stayed and who churned</td>
</tr>
</table>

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

<table>
<tr>
<td colspan="2"><img src="images/code_models.png" width="440"><br>Part 2: defining and training the six models</td>
</tr>
</table>

## Results

All six models were evaluated on the same test set (1,409 customers).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 (5-fold) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.805 | 0.659 | 0.553 | 0.602 | 0.842 | 0.593 |
| KNN | 0.781 | 0.593 | 0.556 | 0.574 | 0.819 | 0.584 |
| XGBoost | 0.796 | 0.643 | 0.516 | 0.573 | 0.837 | 0.577 |
| Decision Tree | 0.789 | 0.622 | 0.527 | 0.570 | 0.826 | 0.578 |
| Random Forest | 0.793 | 0.642 | 0.503 | 0.564 | 0.828 | 0.551 |
| SVM | 0.791 | 0.646 | 0.468 | 0.543 | 0.801 | 0.567 |

<table>
<tr>
<td><img src="images/code_evaluation.png" width="440"><br>Part 3: evaluation metrics and confusion matrices</td>
<td><img src="images/output_results_table.png" width="440"><br>Evaluation metrics for all six models</td>
</tr>
</table>

<img src="images/metric_comparison.png" width="700" alt="Accuracy, precision, recall and F1 for each model"><br>Accuracy, precision, recall and F1 for each model

<img src="images/confusion_matrices.png" width="760" alt="Confusion matrices on the test set"><br>Confusion matrices on the test set

<img src="images/roc_curves.png" width="520" alt="ROC curves"><br>ROC curves

### Comparison with training time, advantages and limitations

| Model | Training time (s) | F1 | Advantages | Limitations |
|---|---|---|---|---|
| Logistic Regression | 0.335 | 0.602 | Fast, simple, easy to explain; coefficients show which features push churn up or down | Assumes a mostly linear relationship, so it can miss complex patterns |
| KNN | 0.004 | 0.574 | No training step; makes no assumptions about the data | Slow at prediction time; sensitive to scaling and to the choice of k |
| XGBoost | 0.276 | 0.573 | Often the most accurate on tabular data; handles imbalance with scale_pos_weight | Many settings to tune; less transparent than simple models |
| Decision Tree | 0.157 | 0.570 | Easy to read as a set of rules; needs no scaling | A single tree can overfit or change a lot with small changes in the data |
| Random Forest | 2.196 | 0.564 | Handles interactions and non-linear patterns; resists overfitting; shows feature importance | Slower and larger than one tree; harder to explain |
| SVM | 6.128 | 0.543 | Flexible, non-linear boundary; works well on scaled data | Slow on large data; probabilities are costly; hard to interpret |

<table>
<tr>
<td colspan="2"><img src="images/output_comparison_table.png" width="440"><br>Model comparison table with advantages and limitations</td>
</tr>
</table>

<table>
<tr>
<td><img src="images/training_time.png" width="440"><br>Training time by model</td>
<td><img src="images/feature_importance.png" width="440"><br>Top 10 features in the Random Forest</td>
</tr>
</table>

## Hyperparameter tuning (bonus)

Logistic Regression was tuned with `GridSearchCV`. Random Forest and XGBoost were tuned with `RandomizedSearchCV`. All used 5-fold cross-validation and F1 as the score.

| Model | Baseline F1 | Tuned F1 | Baseline recall | Tuned recall | Best parameters |
|---|---|---|---|---|---|
| Logistic Regression | 0.602 | 0.608 | 0.553 | 0.765 | `{'C': 0.01, 'class_weight': 'balanced'}` |
| Random Forest | 0.564 | 0.635 | 0.503 | 0.759 | `{'n_estimators': 200, 'min_samples_leaf': 10, 'max_depth': 12, 'class_weight': 'balanced'}` |
| XGBoost | 0.573 | 0.630 | 0.516 | 0.791 | `{'subsample': 0.8, 'scale_pos_weight': 2.77, 'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.03}` |

<table>
<tr>
<td><img src="images/code_tuning.png" width="440"><br>Bonus: GridSearchCV and RandomizedSearchCV</td>
<td><img src="images/output_tuning_table.png" width="440"><br>Results of hyperparameter tuning</td>
</tr>
</table>

<table>
<tr>
<td><img src="images/tuning_comparison.png" width="440"><br>F1 and recall before and after tuning</td>
<td><img src="images/confusion_matrix_tuned.png" width="440"><br>Confusion matrix of the tuned Random Forest</td>
</tr>
</table>

## Conclusion

I trained six classification models on the Telco Customer Churn data: Logistic Regression, Decision Tree, Random Forest, KNN, SVM and XGBoost. On the test set, Logistic Regression had the best F1 score (0.602), with precision 0.659 and recall 0.553. Logistic Regression also had the best ROC-AUC (0.842). KNN trained fastest (0.00 s) and SVM slowest (6.13 s).

Why Logistic Regression came out ahead. Most of the features relate to churn in a fairly direct way (short tenure, month-to-month contracts and higher charges all push the odds up), and a simple model with few settings generalises well. The more complex models had little extra to learn and can start to fit noise. The lead is clear: the second-best model is 0.028 F1 points behind.

Accuracy is misleading here. Only about 26.5% of customers churn, so every model reached a high accuracy, but recall averaged 27 percentage points lower than accuracy: the untuned models miss many of the customers who actually leave. That is why I judged the models mainly on F1 and recall.

Tuning helped. After a cross-validated search, the tuned Random Forest reached an F1 of 0.635 (+0.071) and a recall of 0.759 (+0.257), while precision changed by -0.096. The searches favoured settings that give churners more weight, which catches more of them at the cost of more false alarms. Tuning also changed the ranking: the baseline winner, Logistic Regression, was overtaken by the tuned Random Forest.

Recommendation. If the goal is to find customers who are about to leave so they can be offered a retention deal, I would use the tuned Random Forest, because it has the best F1 after tuning (0.635), which balances catching churners against false alarms. The tuned XGBoost has the highest recall (0.791), so it would be the better pick if missing a churner costs much more than a wasted offer. The result should be treated as a ranking tool, not a guarantee: the models were tested on one split of one dataset, and a next step would be to try a different threshold or cost-sensitive learning once the cost of a missed churner is known.

## Extra: regression metrics

The dataset's target is a yes/no label, so MAE, MSE, RMSE and R2 do not apply to the main task. To show them, I also predicted `MonthlyCharges` with two regression models.

| Model | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|
| Linear Regression | 0.789 | 1.105 | 1.051 | 0.999 |
| Random Forest Regressor | 0.882 | 1.385 | 1.177 | 0.998 |

Both models score close to 1 because the monthly price is mostly set by which services a customer has, so this target is easy to predict. It is shown to demonstrate the regression metrics, not as a finding about churn.

## Dashboard

I also built a Streamlit dashboard in the `app` folder. It has four tabs: Overview, Model comparison, Predict churn and Explore the data. The comparison tab charts any metrics you pick and shows the tuning results. The Predict churn tab estimates the risk of a customer leaving with any of the three tuned models, from a form of customer details, and for Logistic Regression it also shows what pushes the risk up or down.

<!-- LIVE LINK AND VIDEO: paste your links, then delete this line and the closing line.
Live dashboard: [open it here](PASTE-YOUR-STREAMLIT-LINK-HERE). Free apps go to sleep when nobody has used them for a while, so the first load can take about 30 seconds.

Demo video:

PASTE-THE-github.com/user-attachments/assets-LINK-HERE
END -->

<!-- APP SCREENSHOTS: upload app_overview.png, app_model_comparison.png, app_predict.png and app_explore.png to images/, then delete this line and the closing line.
<table>
<tr>
<td><img src="images/app_overview.png" width="440"><br>Dashboard: overview</td>
<td><img src="images/app_model_comparison.png" width="440"><br>Dashboard: model comparison</td>
</tr>
<tr>
<td><img src="images/app_predict.png" width="440"><br>Dashboard: churn risk estimator</td>
<td><img src="images/app_explore.png" width="440"><br>Dashboard: explore the data</td>
</tr>
</table>
END -->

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
git clone https://github.com/Naughty000/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction
pip install -r requirements.txt
jupyter notebook notebook/telco_churn_model_comparison.ipynb
```

For the dashboard, run it yourself:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

It opens at http://localhost:8501 and reads the dataset and the files in `results/`.

## What is in the repository

```
telco-customer-churn-prediction/
  app/         app.py and requirements.txt (Streamlit dashboard)
  dataset/     WA_Fn-UseC_-Telco-Customer-Churn.csv
  notebook/    telco_churn_model_comparison.ipynb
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
