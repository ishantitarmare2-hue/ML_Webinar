
from flask import Flask, render_template,request

import joblib
import pandas as pd
saved = joblib.load("fare_model.joblib")
model, scaler, enc = saved["model"], saved["scaler"], saved["enc"]
num, cat, binary = saved["num"], saved["cat"], saved["binary"]


app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    fare = None
    if request.method == "POST":
        f = request.form
        ride = pd.DataFrame({
            "distance_m": [float(f["distance_m"])],
            "vehicle": [f["vehicle"]],
            "mode": [int(f["mode"])],
            "time_of_day": [f["time_of_day"]],
            "people": [int(f["people"])],
            "bags": [int(f["bags"])],
            "is_tourist": [int(f["is_tourist"])],
        })
        # same steps as in class: transform only, never fit
        new = pd.concat([
            pd.DataFrame(scaler.transform(ride[num]), columns=num),
            pd.DataFrame(enc.transform(ride[cat]), columns=enc.get_feature_names_out()),
            ride[binary].reset_index(drop=True)], axis=1)
        fare = round(model.predict(new)[0])
    return render_template("index.html", fare=fare)   # looks inside templates/





if __name__ == '__main__':
    app.run(debug=True)
