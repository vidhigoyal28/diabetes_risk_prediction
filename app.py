from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import onnxruntime as rt
import joblib

app = Flask(__name__)

# Load ONNX model
sess = rt.InferenceSession("diabetes_model (1).onnx")
input_name = sess.get_inputs()[0].name

# Load scaler ONLY (no imputer now)
scaler = joblib.load("scaler (1).pkl")

# Feature order (IMPORTANT)
feature_names = [
    'gender', 'age', 'hypertension', 'heart_disease',
    'smoking_history', 'bmi', 'HbA1c_level',
    'blood_glucose_level', 'age_bmi'
]

# -----------------------------
def predict(sample):
    df = pd.DataFrame([sample], columns=feature_names)

    # 🔥 FIX: replace imputer with median fill
    df = df.fillna(df.median())

    arr = scaler.transform(df)

    outputs = sess.run(None, {input_name: arr.astype(np.float32)})

    probs = outputs[1][0]
    risk = float(probs[1])  # diabetes probability

    # Decision logic
    if 0.4 < risk < 0.7:
        label = "⚠️ Borderline"
    elif risk >= 0.7:
        label = "🟥 Diabetic"
    else:
        label = "🟩 Not Diabetic"

    return label, round(risk * 100, 2)

# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        gender = int(request.form["gender"])
        age = float(request.form["age"])
        hypertension = int(request.form["hypertension"])
        heart_disease = int(request.form["heart_disease"])
        smoking = int(request.form["smoking"])
        bmi = float(request.form["bmi"])
        hba1c = float(request.form["hba1c"])
        glucose = float(request.form["glucose"])

        # Feature engineering
        age_bmi = age * bmi

        sample = [
            gender, age, hypertension, heart_disease,
            smoking, bmi, hba1c, glucose, age_bmi
        ]

        label, risk = predict(sample)

        return render_template("index.html",
                               prediction=label,
                               risk=risk)

    except Exception as e:
        return f"Error: {str(e)}"

# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)