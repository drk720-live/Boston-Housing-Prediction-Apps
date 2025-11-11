import pickle
import numpy as np
from flask import Flask, request, render_template

app = Flask(__name__)

#Load your trained model

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods = ["POST"])
def predict():
    crim = float(request.form.get("crim"))
    zn = float(request.form.get("zn"))
    indus = float(request.form.get("indus"))
    chas = float(request.form.get("chas"))
    nox = float(request.form.get("nox"))
    rm = float(request.form.get("rm"))
    age = float(request.form.get("age"))
    dis = float(request.form.get("dis"))
    rad = float(request.form.get("rad"))
    tax = float(request.form.get("tax"))
    ptratio = float(request.form.get("ptratio"))
    b = float(request.form.get("b"))
    lstat = float(request.form.get("lstat"))

    # Arrange in the same order your model expects
    feature = np.array([[crim, zn, indus, chas, nox,
                         rm, age, dis, rad, tax,
                         ptratio, b, lstat]])

    pred = model.predict(feature)

    prediction_text = f"Predicted MEDV (House Price): {round(pred[0], 2)} (in $1000s)"

    return render_template("index.html", prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
