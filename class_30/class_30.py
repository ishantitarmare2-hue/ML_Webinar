import pandas as pd 
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)



df = pd.read_csv("class_30/telecom_customers.csv.csv")

#encode text columns

x=pd.get_dummies(df.drop(columns=["customer_id", "churned"]),
                 columns=["city", "plan", "contract"],dtype=int)

y=df["churned"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y)

def report(name,y_true,pred):
    print(f"{name:<34} acc {accuracy_score(y_true, pred):.3f} | precision"
          f"{precision_score(y_true,pred,zero_division=0):.2f} | recall" 
          f"{recall_score(y_true,pred):.2f} | {f1_score(y_true,pred):.2f}")

#=====================SKILL 4:BASELINE==========================

lazy=[0]*len(y_test)
print("BASELINE accuracy:", round(accuracy_score(y_test,lazy),3),
      " | leaves cought(recall)",recall_score(y_test,lazy))

#=====================DATA LLEAKAGE==========================

leaky=DecisionTreeClassifier(max_depth=4,random_state=42).fit(x_train,y_train)
p=leaky.predict(x_test)

print("\nWITH retention_offer_given -> accuracy:",round(accuracy_score(y_test,p),3),
       "| recall:",round(recall_score(y_test,p),3)," <--too good to be true!")


print("TOP columns :",x.columns[leaky.feature_importances_.argsort()])

x=x.drop(columns=["retention_offer_given"])
x_train=x_train.drop(columns=["retention_offer_given"])
x_test=x_test.drop(columns=["retention_offer_given"])

#The offer is given AFTER a customer asks to leave. At prediuction time we won't have it

honest=DecisionTreeClassifier(max_depth=4,random_state=42).fit(x_train,y_train)
p=honest.predict(x_test)
print("\nWITHOUT the leaky column -> accuracy:",round(accuracy_score(y_test,p),3),
       "| recall:",round(recall_score(y_test,p),3)," <--the honest starting point")

