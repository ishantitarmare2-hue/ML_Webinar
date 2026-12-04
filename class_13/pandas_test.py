import pandas as pd
from sklearn.model_selection import  train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

rides=pd.read_csv("class_13/rides.csv")
# print(rides.head())
rides["mode"]=rides["mode"].map({"shared":0,"reserved":1})
rides["is_tourist"]=rides["is_tourist"].map({"no":0,"yes":1})
# print(rides.head())
X=rides.drop(columns="fare_rs")
y=rides["fare_rs"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# print("train: ",len(X_train),"test: ",len(X_test))
num=["distance_m","people","bags"]
cat=["vehicle","time_of_day"]
binary=["mode","is_tourist"]

#onehot encoding
enc=OneHotEncoder(drop="first",sparse_output=False)

cat_train=enc.fit_transform(X_train[cat])
cat_test=enc.transform(X_test[cat])
print(enc.categories_)
print(enc.get_feature_names_out())

#scaling
# mm=MinMaxScaler()
# num_train=mm.fit_transform(X_train[num])
# print(num_train)
scaler=StandardScaler()
num_train=scaler.fit_transform(X_train[num])
num_test=scaler.transform(X_test[num])
# print(scaler.mean_.round(2).tolist())
# print(scaler.scale_.round(2).tolist())

#glue it back together

def glue(num_part,cat_part,X_part):
  return pd.concat([
      pd.DataFrame(num_part,columns=num),
      pd.DataFrame(cat_part, columns=enc.get_feature_names_out()),
      X_part[binary].reset_index(drop=True)],axis=1
  )

train_ready=glue(num_train,cat_train,X_train)
# print("___________________________________________")
# print(train_ready)
# print("_____________________________________________")
test_ready=glue(num_test,cat_test,X_test)

#train and test
model=LinearRegression()
model.fit(train_ready,y_train)

pred=model.predict(test_ready)

print("MAE : ", round(mean_absolute_error(y_test,pred),2))
print("R2 : ", round(r2_score(y_test,pred),3))
# print(model.coef_)
# print(model.intercept_)
for name,w in zip(train_ready.columns,model.coef_):
  print(f"{name:22s} {w:8.2f}")


#new customer
ride=pd.DataFrame({
    "distance_m":[3000],
    "vehicle":["auto"],
    "mode":[1],
    "time_of_day":["evening"],
    "people":[2],
    "bags":[1],
    "is_tourist":[1]})
new=glue(scaler.transform(ride[num]),enc.transform(ride[cat]),ride)
predicted_res=model.predict(new)
