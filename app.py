from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import shap

app = Flask(__name__)

# Load models
with open("rf_clf_model.pkl", "rb") as f:
    rf_clf = pickle.load(f)

with open("mlp_model.pkl", "rb") as f:
    mlp = pickle.load(f)

# Feature names (same order as training)
FEATURE_NAMES = [
    "age", "avg_glucose_level", "bmi",
    "gender_Male", "hypertension_1", "heart_disease_1",
    "ever_married_Yes",
    "work_type_Never_worked", "work_type_Private",
    "work_type_Self_employed", "work_type_children",
    "Residence_type_Urban",
    "smoking_formerly_smoked", "smoking_never_smoked", "smoking_smokes"
]

# Human-readable labels for display
FEATURE_LABELS = {
    "age":                      "Age",
    "avg_glucose_level":        "Avg Glucose Level",
    "bmi":                      "BMI",
    "gender_Male":              "Gender (Male)",
    "hypertension_1":           "Hypertension",
    "heart_disease_1":          "Heart Disease",
    "ever_married_Yes":         "Ever Married",
    "work_type_Never_worked":   "Work: Never Worked",
    "work_type_Private":        "Work: Private",
    "work_type_Self_employed":  "Work: Self-Employed",
    "work_type_children":       "Work: Children",
    "Residence_type_Urban":     "Residence: Urban",
    "smoking_formerly_smoked":  "Formerly Smoked",
    "smoking_never_smoked":     "Never Smoked",
    "smoking_smokes":           "Currently Smokes"
}

# Build SHAP explainer for Random Forest (TreeExplainer - fast & exact)
rf_explainer = shap.TreeExplainer(rf_clf)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/result")
def result():
    return render_template("result.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    age               = float(data["age"])
    avg_glucose_level = float(data["avg_glucose_level"])
    bmi               = float(data["bmi"])
    gender_Male                   = 1 if data["gender"] == "Male" else 0
    hypertension_1                = int(data["hypertension"])
    heart_disease_1               = int(data["heart_disease"])
    ever_married_Yes              = 1 if data["ever_married"] == "Yes" else 0
    work_type_Never_worked        = 1 if data["work_type"] == "Never_worked" else 0
    work_type_Private             = 1 if data["work_type"] == "Private" else 0
    work_type_Self_employed       = 1 if data["work_type"] == "Self-employed" else 0
    work_type_children            = 1 if data["work_type"] == "children" else 0
    Residence_type_Urban          = 1 if data["Residence_type"] == "Urban" else 0
    smoking_formerly_smoked       = 1 if data["smoking_status"] == "formerly smoked" else 0
    smoking_never_smoked          = 1 if data["smoking_status"] == "never smoked" else 0
    smoking_smokes                = 1 if data["smoking_status"] == "smokes" else 0

    features = np.array([[
        age, avg_glucose_level, bmi,
        gender_Male, hypertension_1, heart_disease_1,
        ever_married_Yes,
        work_type_Never_worked, work_type_Private,
        work_type_Self_employed, work_type_children,
        Residence_type_Urban,
        smoking_formerly_smoked, smoking_never_smoked, smoking_smokes
    ]])

    # ── Hybrid prediction ──────────────────────────────────────────────────────
    rf_prob  = rf_clf.predict_proba(features)[:, 1][0]
    mlp_prob = mlp.predict_proba(features)[:, 1][0]
    hybrid_prob = (rf_prob + mlp_prob) / 2
    prediction = int(hybrid_prob > 0.3)

    # ── SHAP values (Random Forest — TreeExplainer) ────────────────────────────
    # shap_values shape: (n_classes, n_samples, n_features)
    shap_vals = rf_explainer.shap_values(features)

    # For binary classification scikit-learn returns list [class0, class1]
    if isinstance(shap_vals, list):
        sv_stroke = shap_vals[1][0]      # class 1 (stroke), first sample
    else:
        # newer shap returns array of shape (n_samples, n_features, n_classes)
        sv_stroke = shap_vals[0, :, 1]

    base_value = (
        rf_explainer.expected_value[1]
        if isinstance(rf_explainer.expected_value, (list, np.ndarray))
        else rf_explainer.expected_value
    )

    # Build list sorted by absolute contribution (descending)
    shap_list = []
    for i, fname in enumerate(FEATURE_NAMES):
        shap_list.append({
            "feature":      fname,
            "label":        FEATURE_LABELS[fname],
            "value":        float(features[0][i]),
            "shap_value":   round(float(sv_stroke[i]), 4),
        })
    shap_list.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    return jsonify({
        "prediction":  prediction,
        "label":       "Stroke Risk Detected" if prediction == 1 else "No Stroke Risk",
        "probability": round(float(hybrid_prob) * 100, 2),
        "rf_prob":     round(float(rf_prob) * 100, 2),
        "mlp_prob":    round(float(mlp_prob) * 100, 2),
        "shap": {
            "base_value":  round(float(base_value), 4),
            "features":    shap_list          # top contributors, sorted
        }
    })


if __name__ == "__main__":
    app.run(debug=True)