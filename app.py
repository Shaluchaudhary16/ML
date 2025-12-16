from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# --------------------------------------------------
# SAFE PATH HANDLING (IMPORTANT)
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
PIPELINE_PATH = os.path.join(BASE_DIR, "pipeline.pkl")

# --------------------------------------------------
# LOAD MODEL & PIPELINE (NO with open())
# --------------------------------------------------
model = joblib.load(MODEL_PATH)
pipeline = joblib.load(PIPELINE_PATH)

# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------
def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

# --------------------------------------------------
# ROUTE
# --------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            data = {
                "longitude": safe_float(request.form.get("longitude")),
                "latitude": safe_float(request.form.get("latitude")),
                "housing_median_age": safe_float(request.form.get("housing_median_age")),
                "total_rooms": safe_float(request.form.get("total_rooms")),
                "total_bedrooms": safe_float(request.form.get("total_bedrooms")),
                "population": safe_float(request.form.get("population")),
                "households": safe_float(request.form.get("households")),
                "median_income": safe_float(request.form.get("median_income")),
                "ocean_proximity": request.form.get("ocean_proximity"),
            }

            # Convert to DataFrame
            input_df = pd.DataFrame([data])

            # Ensure correct column order (VERY IMPORTANT)
            input_df = input_df[pipeline.feature_names_in_]

            # Transform & predict
            transformed = pipeline.transform(input_df)
            prediction = round(model.predict(transformed)[0], 2)

        except Exception as e:
            error = str(e)

    return render_template("index.html", prediction=prediction, error=error)

# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
