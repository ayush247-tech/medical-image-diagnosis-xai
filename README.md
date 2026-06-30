# Explainable AI (XAI) Medical Image Diagnosis Platform

## Overview
A full-stack deep learning platform built to diagnose 14 different thoracic diseases from chest X-rays. Unlike traditional "black-box" models, this platform utilizes Explainable AI (Grad-CAM) to generate visual heatmaps, allowing medical professionals to see exactly *where* the AI is looking to make its diagnosis.

## Tech Stack
* **Deep Learning Engine:** PyTorch, DenseNet121 (Transfer Learning)
* **Explainability:** Grad-CAM (Gradient-weighted Class Activation Mapping)
* **Backend API:** FastAPI, Uvicorn, Python
* **Frontend Dashboard:** React.js, Tailwind CSS, Axios

## Features
* **Multi-Label Classification:** Predicts probabilities for 14 unique conditions (e.g., Pneumonia, Cardiomegaly, Atelectasis).
* **Real-time Inference:** Processes image uploads and returns predictions in seconds.
* **Visual Verification:** Automatically generates and serves Base64 encoded heatmaps to verify the AI's diagnostic reasoning.

## Setup Instructions
1. Clone the repository: `git clone [YOUR_REPO_LINK]`
2. Install backend dependencies: `pip install -r requirements.txt`
3. Run the FastAPI server: `uvicorn api.main:app --reload`
4. Navigate to the frontend: `cd frontend`
5. Install React dependencies: `npm install`
6. Start the dashboard: `npm start`