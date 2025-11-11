import pickle
import numpy as np
from flask import Flask, request, render_template

app = Flask(__name__)

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    # Example: load model (make sure 'model.pkl' exists)
    model = pickle.load(open("model.pkl", "rb"))

    # Get input values from form
    features = [float(x) for x in request.form.values()]
    final_features = [np.array(features)]

    # Make prediction
    pred = model.predict(final_features)
    prediction_text = f"Predicted MEDV (House Price): {round(pred[0], 2)} (in $1000s)"

    return render_template("index.html", prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
