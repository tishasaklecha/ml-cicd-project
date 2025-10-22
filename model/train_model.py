import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Simple dataset
data = pd.DataFrame({
    "area": [1000, 1500, 2000, 2500, 3000],
    "price": [100000, 150000, 200000, 250000, 300000]
})

X = data[["area"]]
y = data["price"]

model = LinearRegression()
model.fit(X, y)

pred = model.predict([[4000]])
print(f"🏠 Predicted price for 4000 sq.ft = {pred[0]}")

# Save trained model
with open("deployment/linear_model.pkl", "wb") as f:
    pickle.dump(model, f)
