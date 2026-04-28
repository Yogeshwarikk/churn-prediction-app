# 🔮 ChurnSight — Customer Churn Prediction System

A professional, SaaS-grade Streamlit app for predicting customer churn using machine learning.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (run once)
python train_model.py

# 3. Launch the app
streamlit run app.py
```

## 📁 Project Structure

```
churn_app/
├── app.py              # Main Streamlit application
├── train_model.py      # Model training script
├── model.pkl           # Pre-trained GradientBoosting model (auto-generated)
├── requirements.txt    # Python dependencies
└── README.md
```

## ✨ Features

| Feature | Description |
|---|---|
| 🏠 Home | KPI overview + platform feature cards |
| 🔮 Prediction | Single-customer form with gauge + probability chart |
| 📁 Batch Upload | CSV upload → bulk predictions + download results |
| 📊 Dashboard | 8 Plotly charts for churn pattern analysis |

## 🧠 Model

- **Algorithm**: Gradient Boosting Classifier (scikit-learn)
- **Pipeline**: StandardScaler → GBM
- **Accuracy**: ~74.8% on synthetic telecom data
- **Features**: age, monthly_charges, contract_type, tenure, internet_service, total_charges

## 📄 CSV Batch Format

```csv
age,monthly_charges,contract_type,tenure,internet_service,total_charges
34,72.5,Month-to-Month,6,Fiber Optic,435.0
55,45.0,Two Year,48,DSL,2160.0
```

`contract_type`: `Month-to-Month` | `One Year` | `Two Year`
`internet_service`: `Fiber Optic` | `DSL` | `No Internet`

## 🎨 Tech Stack

- **Python 3.10+**
- **Streamlit** — UI framework
- **scikit-learn** — ML pipeline
- **Plotly** — Interactive charts
- **Pandas / NumPy** — Data processing

---
*Developed with ❤️ · ChurnSight v1.0*
