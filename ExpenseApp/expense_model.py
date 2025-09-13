import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ---------------------------
# 1. Sample dataset
# ---------------------------
data = {
    "Month": list(range(1, 13)),
    "Food": [3000, 3200, 3100, 3500, 3600, 3700, 3800, 3900, 4000, 4100, 4200, 4300],
    "Rent": [8000, 8000, 8000, 8200, 8200, 8200, 8300, 8300, 8300, 8400, 8400, 8400],
    "Shopping": [1500, 2000, 1700, 2200, 2500, 2300, 2400, 2600, 2700, 3000, 3200, 3500],
    "Transport": [1200, 1100, 1300, 1400, 1500, 1600, 1550, 1650, 1700, 1800, 1900, 2000]
}

df = pd.DataFrame(data)
df["Total_Expense"] = (df[["Food", "Rent", "Shopping", "Transport"]].sum(axis=1)+np.random.randint(-500,500,size=len(df)))

# ---------------------------
# 2. Train Linear Regression Model
# ---------------------------
X = df[["Food", "Rent", "Shopping", "Transport"]]
y = df["Total_Expense"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------
# 3. Prediction Function
# ---------------------------
def predict_expense(food, rent, shopping, transport):
    new_data = np.array([[food, rent, shopping, transport]])
    prediction = model.predict(new_data)
    return round(prediction[0], 2)

# ---------------------------
# 4. Plot Function
# ---------------------------
def plot_expense():
    plt.figure(figsize=(8,5))
    plt.plot(df["Month"], df["Total_Expense"], marker='o', label="Actual Expense")
    plt.plot(df["Month"], model.predict(X), marker='x', linestyle="--", label="Predicted Expense")
    plt.xlabel("Month")
    plt.ylabel("Total Expense (INR)")
    plt.title("Personal Expense Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig("static/expense_plot.png")
    plt.close()
