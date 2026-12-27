# Telco Customer Churn Prediction: Comparing Machine Learning Models

This is my submission for Task 02 of the Devixo Solutions AI/ML Internship Program. I trained six models to predict which telecom customers will leave, compared them fairly, and tuned the best ones.

Report: [report/Task_02_Report.pdf](report/Task_02_Report.pdf)
Notebook: [notebook/telco_churn_model_comparison.ipynb](notebook/telco_churn_model_comparison.ipynb) ([open in Colab](https://colab.research.google.com/github/Naughty000/telco-customer-churn-prediction/blob/main/notebook/telco_churn_model_comparison.ipynb))

## At a glance

| | |
|---|---|
| Problem | Predict customer churn (yes or no), a classification task |
| Dataset | Telco Customer Churn from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7,043 customers |
| Churn rate | 26.5% |
| Models | Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost |
| Best model (F1) | Logistic Regression, F1 0.602 |
| After tuning | Random Forest, F1 0.635, recall 0.759 |
| Tools | Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn |

## The data

Each row is one customer with their services, contract, billing details, tenure and monthly charges, and a Churn column. Only 26.5% of customers churn, so the data is imbalanced. That matters later, because a model that always says "stays" would still look accurate.

<img src="images/class_balance.png" width="520" alt="Customers who stayed and customers who churned"><br>Customers who stayed and customers who churned

## Preprocessing

- `TotalCharges` was stored as text, with 11 blank entries that `isnull()` cannot see. I converted the column to numbers and filled the blanks with 0 (the customers have tenure 0, so nothing has been billed yet).
- No duplicate customer records were found. 22 customers with identical details but different IDs were kept, because different customers can share the same plan.
- I dropped `customerID`, merged "No internet service" and "No phone service" into "No", and added two features: `num_services` and `avg_monthly_spend`.
- Binary columns became 0 and 1, and `InternetService`, `Contract`, `PaymentMethod` were one-hot encoded. That gives 25 features.
- The data was split 80/20 (stratified), and the numeric columns were scaled with a scaler fitted on the training set only, to avoid leaking information from the test set.

<img src="images/eda_churn_by_contract.png" width="520" alt="Churn rate by contract type"><br>Churn rate by contract type

## Models and results

All six models were trained on the same scaled training data and evaluated on the same test set (1,409 customers).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 (5-fold) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.805 | 0.659 | 0.553 | 0.602 | 0.842 | 0.593 |
| KNN | 0.781 | 0.593 | 0.556 | 0.574 | 0.819 | 0.584 |
| XGBoost | 0.796 | 0.643 | 0.516 | 0.573 | 0.837 | 0.577 |
| Decision Tree | 0.789 | 0.622 | 0.527 | 0.570 | 0.826 | 0.578 |
| Random Forest | 0.793 | 0.642 | 0.503 | 0.564 | 0.828 | 0.551 |
| SVM | 0.791 | 0.646 | 0.468 | 0.543 | 0.801 | 0.567 |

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

<img src="images/training_time.png" width="520" alt="Training time by model"><br>Training time by model

<img src="images/feature_importance.png" width="520" alt="Top 10 features in the Random Forest"><br>Top 10 features in the Random Forest

## Hyperparameter tuning (bonus)

Logistic Regression was tuned with `GridSearchCV`. Random Forest and XGBoost were tuned with `RandomizedSearchCV`. All used 5-fold cross-validation and F1 as the score.

| Model | Baseline F1 | Tuned F1 | Baseline recall | Tuned recall | Best parameters |
|---|---|---|---|---|---|
| Logistic Regression | 0.602 | 0.608 | 0.553 | 0.765 | `{'C': 0.01, 'class_weight': 'balanced'}` |
| Random Forest | 0.564 | 0.635 | 0.503 | 0.759 | `{'n_estimators': 200, 'min_samples_leaf': 10, 'max_depth': 12, 'class_weight': 'balanced'}` |
| XGBoost | 0.573 | 0.630 | 0.516 | 0.791 | `{'subsample': 0.8, 'scale_pos_weight': 2.77, 'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.03}` |

<img src="images/tuning_comparison.png" width="620" alt="F1 and recall before and after tuning"><br>F1 and recall before and after tuning

## Conclusion

I trained six classification models on the Telco Customer Churn data: Logistic Regression, Decision Tree, Random Forest, KNN, SVM and XGBoost. On the test set, Logistic Regression had the best F1 score (0.602), with precision 0.659 and recall 0.553. Logistic Regression had the best ROC-AUC (0.842). KNN trained fastest (0.00 s) and SVM slowest (6.13 s).

Why Logistic Regression came out ahead. Most of the features relate to churn in a fairly direct way (short tenure, month-to-month contracts and higher charges all push the odds up), and a simple model with few settings generalises well. The more complex models had little extra to learn and can start to fit noise. The lead is clear: the second-best model is 0.028 F1 points behind.

Accuracy is misleading here. Only about 26.5% of customers churn, so every model reached a high accuracy, but recall averaged 27 percentage points lower than accuracy: the untuned models miss many of the customers who actually leave. That is why I judged the models mainly on F1 and recall.

Tuning helped. After a cross-validated search, the tuned Random Forest reached an F1 of 0.635 (+0.071) and a recall of 0.759 (+0.257), while precision changed by -0.096. The searches favoured settings that give churners more weight, which catches more of them at the cost of more false alarms.

Recommendation. If the goal is to find customers who are about to leave so they can be offered a retention deal, I would use the tuned Random Forest, because it catches the most churners for a similar overall score. The result should be treated as a ranking tool, not a guarantee: the models were tested on one split of one dataset, and a next step would be to try a different threshold or cost-sensitive learning once the cost of a missed churner is known.

## Extra: regression metrics

The dataset's target is a yes/no label, so MAE, MSE, RMSE and R2 do not apply to the main task. To show them, I also predicted `MonthlyCharges` with two regression models.

| Model | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|
| Linear Regression | 0.789 | 1.105 | 1.051 | 0.999 |
| Random Forest Regressor | 0.882 | 1.385 | 1.177 | 0.998 |

## Code and output screenshots

<img src="images/code_preprocessing.png" width="700" alt="Part 1: loading, cleaning, encoding, splitting and scaling"><br>Part 1: loading, cleaning, encoding, splitting and scaling

<img src="images/code_models.png" width="700" alt="Part 2: defining and training the six models"><br>Part 2: defining and training the six models

<img src="images/code_evaluation.png" width="700" alt="Part 3: evaluation metrics and confusion matrices"><br>Part 3: evaluation metrics and confusion matrices

<img src="images/code_tuning.png" width="700" alt="Bonus: GridSearchCV and RandomizedSearchCV"><br>Bonus: GridSearchCV and RandomizedSearchCV

<img src="images/output_missing_values.png" width="700" alt="Blank TotalCharges values found and handled"><br>Blank TotalCharges values found and handled

<img src="images/output_results_table.png" width="700" alt="Evaluation metrics for all six models"><br>Evaluation metrics for all six models

<img src="images/output_comparison_table.png" width="700" alt="Model comparison table with advantages and limitations"><br>Model comparison table with advantages and limitations

<img src="images/output_tuning_table.png" width="700" alt="Results of hyperparameter tuning"><br>Results of hyperparameter tuning


## Running it

```bash
git clone https://github.com/Naughty000/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction
pip install -r requirements.txt
jupyter notebook notebook/telco_churn_model_comparison.ipynb
```

Or open the notebook in Colab with the link at the top and run all cells. It saves the charts to `images/` and the result tables to `results/`.

## What is in the repository

```
telco-customer-churn-prediction/
  dataset/     WA_Fn-UseC_-Telco-Customer-Churn.csv
  notebook/    telco_churn_model_comparison.ipynb
  images/      charts and screenshots
  results/     CSV and JSON result tables
  report/      Task_02_Report.pdf and build_report.py
  requirements.txt
  README.md
```

## Author

Arooj Abbas, AI/ML internship at Devixo Solutions
GitHub: [Naughty000](https://github.com/Naughty000)
