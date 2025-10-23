# 🧠 MLOps Modular Churn Prediction Pipeline

This project demonstrates a full end-to-end MLOps pipeline for predictive modeling using modern tools like FastAPI, MLflow, Docker, GitHub Actions, and Streamlit. Its defining characteristic is a modular predictive architecture: each stage — data ingestion, preprocessing, model training, evaluation, and deployment — is implemented as an interchangeable module. That design lets you adapt quickly to new datasets, algorithms, and business use cases by swapping modules without refactoring core logic.

The system includes model training with Scikit-learn and experiment tracking via MLflow, a RESTful API served with FastAPI (Dockerized), and live deployment via Railway exposing /predict and /docs endpoints. Every prediction request is logged to a CSV audit trail for traceability. CI/CD automation with GitHub Actions handles linting, tests, and deployment, while a Streamlit frontend offers an interactive interface for exploring predictions and results.

The technology stack is Python 3.10, Scikit-learn, Pandas, NumPy, FastAPI, Uvicorn, MLflow, Joblib, Docker, GitHub Actions, Streamlit, and Railway cloud hosting; together these provide reproducibility, automation, and deployment agility in a single, maintainable predictive application.

To run locally:
git clone https://github.com/YOUR_USERNAME/mlops-churn-pipeline.git
cd mlops-churn-pipeline
conda create -n mlops-churn python=3.10
conda activate mlops-churn
pip install -r requirements.txt
uvicorn api.main:app --reload

cpp
Copy code
Open http://localhost:8000/docs to view the interactive API documentation. To launch the Streamlit dashboard:
streamlit run app.py

less
Copy code
Visit http://localhost:8501 to interact with the frontend.

A live demo of the deployed API is available at https://mlops-churn-pipeline-production.up.railway.app/docs and the Streamlit frontend can be run locally or deployed to Streamlit Cloud for demonstrations.

Every push to main triggers GitHub Actions for automated linting, testing, and deployment; the pipeline verifies API health, validates the /predict route, and continuously deploys to Railway. You can display CI status with:
![CI](https://github.com/YOUR_USERNAME/mlops-churn-pipeline/actions/workflows/deploy.yml/badge.svg)

The repository layout is organized for clarity and quick navigation:
├── api/
│ ├── main.py
│ └── init.py
├── tests/
│ ├── test_api.py
│ └── test_predict.py
├── model.joblib
├── features.joblib
├── app.py
├── Dockerfile
├── requirements.txt
├── .github/workflows/deploy.yml
└── README.md

kotlin
Copy code

Built by @DrWesMilam as part of a professional MLOps portfolio demonstrating scalable, modular, and producti
