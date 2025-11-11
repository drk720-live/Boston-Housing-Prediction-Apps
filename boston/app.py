import pickle
import numpy as np
from flask import Flask, request, render_template
import os

app = Flask(__name__)

# Load model once at startup (more efficient)
MODEL_PATH = "model.pkl"
try:
    model = pickle.load(open(MODEL_PATH, "rb"))
except FileNotFoundError:
    print(f"Error: {MODEL_PATH} not found!")
    model = None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Check if model is loaded
        if model is None:
            return render_template("index.html", 
                                 prediction_text="Error: Model not loaded")
        
        # Get input values from form
        features = [float(x) for x in request.form.values()]
        
        # Validate feature count (Boston Housing has 13 features)
        expected_features = 13  # Adjust based on your model
        if len(features) != expected_features:
            return render_template("index.html", 
                                 prediction_text=f"Error: Expected {expected_features} features, got {len(features)}")
        
        # Prepare features for prediction
        final_features = [np.array(features)]
        
        # Make prediction
        pred = model.predict(final_features)
        prediction_text = f"Predicted MEDV (House Price): ${round(pred[0], 2)}k"
        
        return render_template("index.html", prediction_text=prediction_text)
    
    except ValueError:
        return render_template("index.html", 
                             prediction_text="Error: Please enter valid numeric values")
    except Exception as e:
        return render_template("index.html", 
                             prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    # Use environment variable for debug mode
    debug_mode = os.environ.get('FLASK_DEBUG', 'False') == 'True'
    app.run(debug=debug_mode, host='0.0.0.0', port=5000)
