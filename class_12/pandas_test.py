import pandas as pd
from sklearn.linear_model import LinearRegression

orders = pd.read_csv("class_12/delivery.csv")
print(orders.head(10))
# print(orders.info())
x = orders[["distance_km"]] #what we know
y = orders["delivery_minutes"] #what we want to predict

model = LinearRegression()
model.fit(x,y)
m = model.coef_[0]
c = model.intercept_
print("m (slope) :", round(m, 3))
print("c (intercept) :", round(c, 3))
one = pd.DataFrame({"distance_km":[6]})
pred = model.predict(one) [0]
print("model, 6km :",round(pred,1))