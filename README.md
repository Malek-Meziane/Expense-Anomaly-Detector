# Expense Anomaly Detector

A machine learning project that detects fraudulent credit card 
transactions using XGBoost and explains predictions with SHAP.

## Demo
![Demo](expense-fraud.gif)

## Results
| Model | ROC-AUC | Fraud Precision | Fraud Recall |
|-------|---------|-----------------|--------------|
| Isolation Forest | 0.9388 | 0.16 | 0.18 |
| XGBoost | 0.9716 | 0.90 | 0.79 |

## Dataset
Download the Credit Card Fraud Detection dataset from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place `creditcard.csv` in the `data/` folder.

## Setup
```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/expense_anomaly.git
cd expense_anomaly

# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows
source .venv/bin/activate    # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

## Run the app
```bash
streamlit run app.py
```

## Project structure
expense_anomaly/
├── data/                    ← place creditcard.csv here
├── src/
│   ├── load_data.py         ← data loading and cleaning
│   ├── feature_engineering.py ← feature creation
│   ├── preprocessing.py     ← scaling and splitting
│   ├── models.py            ← Isolation Forest + XGBoost
│   └── explainability.py    ← SHAP explanations
├── outputs/                 ← saved plots
├── app.py                   ← Streamlit app
└── requirements.txt

## Technical choices
- **Isolation Forest** — unsupervised baseline, no labels needed
- **XGBoost** — supervised model with scale_pos_weight to handle 
  the 600:1 class imbalance
- **SHAP** — explains individual predictions for fraud analysts
- **Threshold slider** — lets analysts tune the precision/recall 
  tradeoff without touching code