# 📉 Telco Customer Churn Prediction

Predicts which telecom customers are likely to cancel, explains why, and picks a decision threshold that minimises retention-campaign cost.

**🔗 Live demo:** https://YOUR-APP.streamlit.app

## Results (test set, used once)

| Metric | Value |
|---|---|
| Model | XGBoost (Optuna-tuned) |
| ROC-AUC | 0.849 |
| PR-AUC | 0.667 |
| Churn recall / precision | 69% / 60% |
| Decision threshold | 0.64 (cost-optimal on validation) |

## Approach

1. EDA and cleaning (`TotalCharges` blanks are new customers → 0)
2. Stratified train / validation / test split (60 / 20 / 20)
3. scikit-learn `Pipeline` with one-hot encoding
4. Baselines (Logistic Regression, Random Forest, LightGBM, XGBoost) with 5-fold CV
5. XGBoost tuned with Optuna on CV PR-AUC (training set only)
6. Threshold chosen on validation by minimising business cost
7. Final evaluation on the untouched test set
8. SHAP explanations → business recommendations
9. Experiments tracked with MLflow (SQLite backend)

## Key churn drivers

Month-to-month contracts · short tenure · high monthly charges · fibre optic internet · no online security / tech support · electronic check payments

## Project structure

```
├── app.py                         Streamlit demo
├── models/churn_model.joblib      trained pipeline + threshold
├── notebooks/CustomerChurn_Portfolio.ipynb
├── figures/                       EDA, SHAP, evaluation plots
└── requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain, download the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), set `DATA_PATH` in the notebook and run all cells.
