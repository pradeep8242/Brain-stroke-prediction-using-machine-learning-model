# 🧠 Stroke Prediction System

### A Machine Learning Based Web Application

Predicting the possibility of stroke using patient health-related information and machine learning models.

---

## 📌 About the Project

This project is a simple web-based application developed to explore how machine learning can be used in healthcare-related prediction tasks.

The system takes health-related information as input and uses two machine learning models — **Random Forest** and **Multi-Layer Perceptron (MLP)** — to generate a combined prediction.

The main goal of this project was to understand how trained ML models can be integrated into a working web application.

## ✨ Key Features

- 🩺 User-friendly interface for entering health information.
- 🤖 Stroke prediction using machine learning.
- 🌳 Random Forest and MLP model integration.
- 🔗 Hybrid prediction approach.
- 📊 Prediction probability display.
- 🔍 SHAP-based feature contribution explanation.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Backend web framework |
| Scikit-learn | Machine learning models |
| NumPy & Pandas | Data processing |
| SHAP | Model explainability |
| HTML, CSS & JavaScript | Frontend development |

## 🤖 Machine Learning Models

This project uses two trained models:

- **Random Forest Classifier**
- **Multi-Layer Perceptron (MLP)**

Their prediction probabilities are combined to produce a hybrid prediction.

## 📂 Project Structure

```text
Stroke-Prediction/
│
├── app.py
├── rf_clf_model.pkl
├── mlp_model.pkl
├── requirements.txt
│
└── templates/
    ├── index.html
    └── result.html
```

## 🚀 Run the Project Locally

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

**2. Open the project folder**

```bash
cd Stroke-Prediction
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python app.py
```

**5. Open in your browser**

```text
[https://brain-stroke-prediction-using-machine-bvug.onrender.com/](https://brain-stroke-prediction-using-machine-bvug.onrender.com/)
```

## 🎯 Project Objective

The purpose of this project is to gain practical experience in machine learning, model integration, and web application development.

## ⚠️ Disclaimer

This project is developed for educational purposes only. The predictions are not medical advice and should not be used for actual diagnosis or treatment decisions.

---

### Made with Python & Machine Learning ❤️
