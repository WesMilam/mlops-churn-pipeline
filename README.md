# 🧠 MLOps Churn Prediction Pipeline

This project demonstrates a **full end-to-end MLOps pipeline** for predicting customer churn, built with FastAPI, MLflow, Docker, GitHub Actions, and Streamlit.

What makes it stand out is its **out-of-the-box versatility**: the pipeline can supplement sparse inputs with **synthetic data**, supports **continuous retraining as new data flows in**, and requires **minimal coding** to adapt across industries.


---

## 🚀 Features

- ✅ Model training with Scikit-learn and experiment tracking via MLflow
- ✅ RESTful API served with FastAPI (Dockerized)
- ✅ Live deployment via Railway with `/predict` and `/docs` endpoints
- ✅ Logging of every prediction request (CSV audit trail)
- ✅ CI/CD pipeline with linting and tests via GitHub Actions
- ✅ Streamlit frontend for human-friendly interaction

---

## 📦 Tech Stack

- Python 3.10
- Scikit-learn, Pandas, NumPy
- FastAPI, Uvicorn
- MLflow, Joblib
- Docker
- GitHub Actions
- Streamlit
- Railway (Cloud hosting)

---
## 🗺️ Pipeline Overview

```mermaid
flowchart LR
    A[Raw Data Sources<br/>CSV/DB/Parquet/API] --> B[Ingestion & Validation]
    B --> C{Data Sufficiency?}
    C -- Yes --> D[Feature Engineering]
    C -- No --> S[Synthetic Data Augmentation]
    S --> D
    D --> E[Model Training<br/>MLflow Tracking]
    E --> F[Model Registry<br/>MLflow/Artifacts]
    F --> G[FastAPI /predict]
    G --> H[Streamlit Frontend]
    G --> L[Logging & Audit Trail<br/>CSV/DB]
    H --> G
    E --> R[Scheduled / Event-Driven Retraining]


## 🧪 Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/mlops-churn-pipeline.git
cd mlops-churn-pipeline
```

### 2. Create and Activate a Virtual Environment

```bash
conda create -n mlops-churn python=3.10
conda activate mlops-churn
pip install -r requirements.txt
```

### 3. Start the FastAPI Server

```bash
uvicorn api.main:app --reload
```

Then open your browser to:
```
http://localhost:8000/docs
```

---

## 📊 Run the Streamlit Frontend

```bash
streamlit run app.py
```

Then visit:
```
http://localhost:8501
```

---

## 🌐 Live Demo (Deployed)

- 🚀 **API**: [https://mlops-churn-pipeline-production.up.railway.app/docs](https://mlops-churn-pipeline-production.up.railway.app/docs)
- 💻 **Frontend**: Run `streamlit run app.py` locally (or deploy to Streamlit Cloud)

---

## ✅ CI/CD Pipeline

Every push to `main` triggers GitHub Actions:

- Linting with flake8
- Tests for API health and `/predict` route
- Auto-deployment to Railway

Badge (add this after first public push):

```
![CI](https://github.com/YOUR_USERNAME/mlops-churn-pipeline/actions/workflows/deploy.yml/badge.svg)
```

---

## 📁 Project Structure

```
├── api/
│   ├── main.py
│   └── __init__.py
├── tests/
│   ├── test_api.py
│   └── test_predict.py
├── model.joblib
├── features.joblib
├── app.py
├── Dockerfile
├── requirements.txt
├── .github/workflows/deploy.yml
└── README.md
```

---

```md
## 🌟 Why This Project is Unique

Unlike many demo pipelines, this one is **deployment-ready and domain-flexible**:

- 🔄 **Self-retraining pipeline** – Automatically adapts as new data arrives (scheduled or event-driven).
- 🧪 **Synthetic data augmentation** – Stabilizes training when real-world data is limited or imbalanced.
- ⚡ **Minimal coding required** – Prebuilt FastAPI, MLflow, and Streamlit integrations enable fast adoption.
- 📦 **Reusable design** – Swap the dataset/feature config to repurpose beyond churn with minimal changes.

### Potential Applications
- 📱 **Telecom & SaaS** – Subscriber churn detection and retention targeting
- 🛒 **E-commerce** – Repeat-purchase propensity and campaign personalization
- 💳 **Banking & Fintech** – Account attrition risk and proactive outreach
- 🏥 **Healthcare** – Patient disengagement / program adherence risk
- 🏛 **Public Sector** – Participation and benefit-utilization monitoring

> By combining **synthetic augmentation**, **continuous learning**, and **MLOps best practices**, this project functions as a **deployable AI analyst**—ready to plug into real-world decision flows with minimal setup.


## ✨ Credits

Built by @DrWesMilam as part of a professional MLOps portfolio.
