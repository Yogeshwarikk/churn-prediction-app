"""
Train and save a churn prediction model.
Run this once to generate the model.pkl file.
"""
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Reproducibility
np.random.seed(42)
n = 2000

# Simulate realistic telecom churn data
tenure = np.random.exponential(scale=30, size=n).clip(1, 72).astype(int)
monthly_charges = np.random.normal(65, 25, n).clip(18, 120)
contract_type = np.random.choice([0, 1, 2], size=n, p=[0.5, 0.25, 0.25])  # 0=Month-to-Month, 1=One year, 2=Two year
internet_service = np.random.choice([0, 1, 2], size=n, p=[0.5, 0.35, 0.15])  # 0=Fiber, 1=DSL, 2=No
age = np.random.randint(18, 75, size=n)
total_charges = (monthly_charges * tenure + np.random.normal(0, 50, n)).clip(20)

# Churn probability based on features
churn_prob = (
    0.4 * (contract_type == 0).astype(float)
    - 0.3 * (contract_type == 2).astype(float)
    + 0.2 * (internet_service == 0).astype(float)
    - 0.1 * (tenure / 72)
    + 0.15 * (monthly_charges / 120)
    - 0.05 * (age / 75)
    + np.random.normal(0, 0.1, n)
).clip(0.05, 0.95)

churn = (np.random.random(n) < churn_prob).astype(int)

df = pd.DataFrame({
    "age": age,
    "monthly_charges": monthly_charges,
    "contract_type": contract_type,
    "tenure": tenure,
    "internet_service": internet_service,
    "total_charges": total_charges,
    "churn": churn
})

X = df.drop("churn", axis=1)
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42))
])
model.fit(X_train, y_train)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print(f"✅ Model trained. Test accuracy: {model.score(X_test, y_test):.3f}")
print(f"   Churn rate in data: {y.mean():.2%}")
print("   model.pkl saved.")
