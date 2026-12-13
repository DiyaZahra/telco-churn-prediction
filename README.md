# Telco Customer Churn Predictor

A Streamlit app that predicts whether a telecom customer is likely to churn, using a Random Forest classifier trained on the IBM Telco Customer Churn dataset.
Live demo: https://telco-churn-prediction-p.streamlit.app/

## Run locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

`train_model.py` needs [`WA_Fn-UseC_-Telco-Customer-Churn.csv`](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) in the project folder and creates `churn_model.joblib`.

## Model comparison

All models were trained on the same 80/20 stratified split (`random_state=42`) with scaled features. Accuracy, precision, recall, F1 and ROC AUC are on the test set; precision, recall and F1 are for the churn class. CV F1 is the 5-fold cross-validation score on the training set. All results come from `churn_pred.ipynb`.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV F1 |
|---|---|---|---|---|---|---|
| Hist Gradient Boosting (balanced) | 0.742 | 0.508 | 0.810 | 0.625 | 0.844 | 0.632 |
| **Random Forest (balanced)** | 0.753 | 0.523 | 0.797 | 0.631 | 0.843 | 0.631 |
| Logistic Regression (balanced) | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 | 0.628 |
| Bagging of Decision Trees (balanced) | 0.747 | 0.515 | 0.791 | 0.624 | 0.841 | 0.626 |
| SVC (balanced) | 0.747 | 0.516 | 0.767 | 0.617 | 0.818 | 0.624 |
| Stacking (LR, KNN, Decision Tree) | 0.798 | 0.628 | 0.583 | 0.605 | 0.844 | 0.602 |
| Decision Tree (balanced) | 0.738 | 0.504 | 0.786 | 0.614 | 0.824 | 0.601 |
| Logistic Regression | 0.807 | 0.658 | 0.567 | 0.609 | 0.842 | 0.594 |
| Gradient Boosting | 0.798 | 0.654 | 0.505 | 0.570 | 0.842 | 0.582 |
| Naive Bayes | 0.656 | 0.427 | 0.866 | 0.572 | 0.809 | 0.581 |
| KNN | 0.769 | 0.567 | 0.553 | 0.560 | 0.812 | 0.581 |
| AdaBoost | 0.805 | 0.662 | 0.540 | 0.595 | 0.841 | 0.567 |

## Observations

- **Random Forest** and **Hist Gradient Boosting** are effectively tied on cross-validation (F1 0.631 vs 0.632). Random Forest was chosen as the final model because it has slightly better accuracy (CV 0.756 vs 0.749) and better test F1.
- **Logistic Regression (balanced)** performs almost as well as the tree ensembles, so a simple linear model is a strong option for this data.
- **Models trained with balanced class weights** trade accuracy and precision for recall. For churn prediction, finding the customers who will leave matters more than overall accuracy, so they were preferred.
- **Logistic Regression (unbalanced)** has the highest accuracy, but it misses about 43% of churners (recall 0.567).
- **Gradient Boosting** and **AdaBoost**, trained without class weights, show the same pattern: high accuracy but low recall.
- **Naive Bayes** has the highest recall but the lowest accuracy and precision.
- **KNN** handles this imbalanced data poorly, with low recall and F1.
- Differences between the top models are very small, about 1 point of F1.

## Note on the app

The app does not ask for total charges. It estimates them as tenure × monthly charges. Because the model uses balanced class weights, treat the churn probability as a risk score rather than an exact chance.

## Files

- `churn_pred.ipynb` - EDA, model training and comparison
- `app.py` - Streamlit app
- `train_model.py` - trains the model and saves it
- `requirements.txt` - dependencies
