# 🧠 MLOps Modular Churn Prediction Pipeline

This project demonstrates a full end-to-end MLOps pipeline for predictive modeling using modern tools like FastAPI, MLflow, Docker, GitHub Actions, and Streamlit. The pipeline’s unique feature is its modular predictive architecture — each stage (data ingestion, preprocessing, model training, evaluation, and deployment) is built as an interchangeable module. This design allows developers to rapidly adapt the pipeline to new datasets, algorithms, or business cases simply by switching modules without rewriting core logic.

The system provides model training with Scikit-learn and experiment tracking via MLflow, a RESTful API served with FastAPI (Dockerized), and live deployment via Railway with /predict and /docs endpoints. Every prediction request is logged as part of a CSV audit trail, and the project includes a full CI/CD pipeline with linting and automated tests using GitHub Actions. A Streamlit frontend offers an accessible interface for human-friendly interaction, enabling quick testing and visualization of model results.

The tech stack includes Python 3.10, Scikit-learn, Pandas, NumPy, FastAPI, Uvicorn, MLflow, Joblib, Docker, GitHub Actions, Streamlit, and Railway cloud hosting. Together, these tools demonstrate how modern MLOps frameworks can combine reproducibility, automation, and deployment agility within a single predictive application.

To run locally, clone the repository using:

git clone https://github.com/YOUR_USERNAME/mlops-churn-pipeline.git  
cd mlops-churn-pipeline  

Create and activate a virtual environment:

conda create -n mlops-churn python=3.10  
conda activate mlops-churn  
pip install -r requirements.txt  

Start the FastAPI server:

uvicorn api.main:app --reload  

Then open your browser to http://localhost:8000/docs to access the interactive API documentation.

To run the Streamlit frontend, execute:

streamlit run app.py  

and visit http://localhost:8501 to interact with the dashboard.

A live demo of the deployed API can be found at:  
https://mlops-churn-pipeline-production.up.railway.app/docs  
The frontend can be run locally or deployed to Streamlit Cloud for demonstration purposes.

Every push to main triggers GitHub Actions for automated linting, testing, and deployment. The pipeline checks API health, validates the /predict route, and performs continuous deployment to Railway. You can include a badge in the README once the workflow is public:

![CI](https://github.com/YOUR_USERNAME/mlops-churn-pipeline/actions/workflows/deploy.yml/badge.svg)

The repository structure is as follows:

api/ contains the FastAPI application.  
tests/ includes test cases for both API endpoints and model prediction.  
model.joblib and features.joblib store the serialized model and feature set.  
app.py serves as the Streamlit frontend.  
Dockerfile defines the containerized environment.  
.github/workflows/deploy.yml defines the CI/CD pipeline.  

Built by @DrWesMilam as part of a professional MLOps portfolio demonstrating scalable, modular, and production-ready machine learning pipelines.
