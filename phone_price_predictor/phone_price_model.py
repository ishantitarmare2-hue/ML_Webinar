"""
What is my old phone worth?  --  Old Phone Price Predictor
codeWithShivah  ·  ML Class 19  ·  homework walkthrough

Data : phones.csv  (34 real used-phone ads from OLX Varanasi, 5 Dec 2026)
Recipe: same as the Varanasi Ride Fare Predictor.

PART A = the homework recipe as given  (fails on real data -- on purpose, we discuss why)
PART B = two small fixes that make it work

Run:  python phone_price_model.py      (phones.csv must be in the same folder)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# =============================================================== PART A
# ------------------------------------------------ STEP 1: load and look
phones = pd.read_csv("phones.csv")
print(phones.head(10))
print("\nrows, columns:", phones.shape)
print(phones.isna().sum().sum(), "missing values")
print("\n", phones["brand"].value_counts(), sep="")
print("\n", phones["price_rs"].describe().round(), sep="")

# ------------------------------------------------ STEP 2: text -> numbers
# yes/no -> 1/0.  condition has an ORDER (fair < good < like_new) -> 1/2/3
phones["has_box"]   = phones["has_box"].map({"no": 0, "yes": 1})
phones["has_bill"]  = phones["has_bill"].map({"no": 0, "yes": 1})
phones["condition"] = phones["condition"].map({"fair": 1, "good": 2, "like_new": 3})

# ------------------------------------------------ STEP 3: split BEFORE anything else
X = phones.drop(columns="price_rs")
y = phones["price_rs"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\ntrain:", len(X_train), "  test:", len(X_test))

num    = ["age_months", "ram_gb", "storage_gb", "condition"]   # numbers -> scale
cat    = ["brand"]                                             # text    -> one-hot
binary = ["has_box", "has_bill"]                               # already 0/1

# ------------------------------------------------ STEP 4: one-hot encode brand
# handle_unknown="ignore": a brand seen only in test becomes all zeros instead of crashing
enc = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
cat_train = enc.fit_transform(X_train[cat])    # learn brands from TRAIN only
cat_test  = enc.transform(X_test[cat])         # only convert
print("\nbrand columns:", list(enc.get_feature_names_out()))

# ------------------------------------------------ STEP 5: scale the number columns
scaler = StandardScaler()
num_train = scaler.fit_transform(X_train[num])  # learn mean & std from TRAIN only
num_test  = scaler.transform(X_test[num])
print("mean:", scaler.mean_.round(1))
print("std :", scaler.scale_.round(1))

# ------------------------------------------------ STEP 6: glue everything side by side
def glue(num_part, cat_part, X_part):
    return pd.concat([
        pd.DataFrame(num_part, columns=num),
        pd.DataFrame(cat_part, columns=enc.get_feature_names_out()),
        X_part[binary].reset_index(drop=True)], axis=1)

train = glue(num_train, cat_train, X_train)
test  = glue(num_test,  cat_test,  X_test)
print("final training table:", train.shape)

# ------------------------------------------------ STEP 7: train
model = LinearRegression()
model.fit(train, y_train)

# ------------------------------------------------ STEP 8: test on phones it never saw
pred = model.predict(test)
print("\n===== PART A: test phones =====")
for real, p in zip(y_test, pred):
    print(f"real Rs {real:>6}   model Rs {p:>8.0f}")
print("MAE:", round(mean_absolute_error(y_test, pred)))
print("R2 :", round(r2_score(y_test, pred), 3))

print("\n--- Part A weights ---")
for name, w in sorted(zip(train.columns, model.coef_), key=lambda t: -abs(t[1])):
    print(f"{name:<16} {w:>9.0f}")
print(f"{'intercept':<16} {model.intercept_:>9.0f}")
# A negative price, big misses, R2 far below 0.  Why?
#  1. 27 phones but 8 brand columns -> some brands have 1-2 phones -> noise
#  2. prices are lopsided (most Rs 3-6k, a few iPhones Rs 45-65k)

# =============================================================== PART B
# Fix 1: brand -> is_apple (1/0).  On OLX the real gap is iPhone vs everything else.
# Fix 2: predict log(price).  Phones lose value in %, not fixed rupees.
#        np.exp() turns the answer back into rupees -- and it can never be negative.
phones["is_apple"] = (phones["brand"] == "apple").astype(int)

X = phones.drop(columns=["price_rs", "brand"])
y = np.log(phones["price_rs"])                                    # <- Fix 2
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num    = ["age_months", "ram_gb", "storage_gb", "condition"]
binary = ["is_apple", "has_box", "has_bill"]                      # <- Fix 1

scaler = StandardScaler()
train = pd.concat([pd.DataFrame(scaler.fit_transform(X_train[num]), columns=num),
                   X_train[binary].reset_index(drop=True)], axis=1)
test  = pd.concat([pd.DataFrame(scaler.transform(X_test[num]), columns=num),
                   X_test[binary].reset_index(drop=True)], axis=1)

model = LinearRegression()
model.fit(train, y_train)

pred_rs = np.exp(model.predict(test))   # back to rupees
real_rs = np.exp(y_test)
print("\n===== PART B: test phones =====")
for real, p in zip(real_rs, pred_rs):
    print(f"real Rs {real:>6.0f}   model Rs {p:>7.0f}")
print("MAE:", round(mean_absolute_error(real_rs, pred_rs)))
print("R2 :", round(r2_score(real_rs, pred_rs), 3))
# R2 stays near 0 because all 7 test phones happen to be cheap (Rs 2,800-6,000):
# with so little spread, R2 can't tell much. Trust MAE in rupees here.

print("\n--- Part B weights (exp(weight) = 'times the price') ---")
for name, w in sorted(zip(train.columns, model.coef_), key=lambda t: -abs(t[1])):
    print(f"{name:<12} {w:>6.2f}   x{np.exp(w):.2f}")
print(f"{'intercept':<12} {model.intercept_:>6.2f}   = Rs {np.exp(model.intercept_):,.0f}")

# ------------------------------------------------ STEP 10: what is MY phone worth?
# change these values to your own phone
mine = pd.DataFrame({"age_months": [12], "ram_gb": [8], "storage_gb": [128], "condition": [2],
                     "is_apple": [0], "has_box": [1], "has_bill": [1]})
mine_ready = pd.concat([pd.DataFrame(scaler.transform(mine[num]), columns=num), mine[binary]], axis=1)
print("\nMy phone is worth about Rs", round(np.exp(model.predict(mine_ready)[0])))
