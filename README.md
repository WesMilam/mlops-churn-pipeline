# 🧠 MLOps Modular Churn Prediction Pipeline

This project demonstrates a full end-to-end MLOps pipeline for **predictive modeling** using modern tools like **FastAPI**, **MLflow**, **Docker**, **GitHub Actions**, and **Streamlit**.

The pipeline’s **unique feature** is its **modular predictive architecture** — each stage (data ingestion, preprocessing, model training, evaluation, and deployment) is built as an interchangeable module. This design allows developers to rapidly adapt the pipeline to new datasets, algorithms, or business cases simply by switching modules, without rewriting core logic.

---

## 🚀 Features

- ✅ **Modular predictive architecture** — swap or extend components for new datasets or models  
- ✅ Model training with Scikit-learn and experiment tracking via MLflow  
- ✅ RESTful API served with FastAPI (Dockerized)  
- ✅ Live deployment via Railway with `/predict` and `/docs` endpoints  
- ✅ Logging of every prediction request (CSV audit trail)  
- ✅ CI/CD pipeline with linting and tests via GitHub Actions  
- ✅ Streamlit frontend for human-friendly interaction  

---

## 📦 Tech Stack

- **Python** 3.10  
- **Scikit-learn**, **Pandas**, **NumPy**  
- **FastAPI**, **Uvicorn**  
- **MLflow**, **Joblib**  
- **Docker**  
- **GitHub Actions**  
- **Streamlit**  
- **Railway** (Cloud hosting)

---

## 🧪 Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/mlops-churn-pipeline.git
cd mlops-churn-pipeline
