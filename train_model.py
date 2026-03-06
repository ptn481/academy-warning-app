import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

data = pd.read_csv("train.csv")

# chỉ giữ cột số
data = data.select_dtypes(include=['int64','float64'])

# xử lý NaN
data = data.fillna(0)

X = data.drop("Academic_Status", axis=1)
y = data["Academic_Status"]

model = LogisticRegression(max_iter=500)
model.fit(X, y)

# lưu model + feature names
pickle.dump({
    "model": model,
    "features": list(X.columns)
}, open("academic_model.pkl","wb"))

print("Model trained and saved")