# 🔎 TruthLens — AI-Powered Fake News Detection Platform

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react)](https://react.dev)
[![BERT](https://img.shields.io/badge/BERT-110M%20params-orange?logo=huggingface)](https://huggingface.co)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)](https://docker.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-336791?logo=postgresql)](https://postgresql.org)

> A production-grade, end-to-end AI platform for detecting fake news and verifying factual claims — combining deep learning, NLP, real-time fact checking, and source credibility analysis.

---

## ✨ Features

- **Multi-Layered Detection:** Combines a fast TF-IDF baseline with a powerful fine-tuned BERT model for nuanced and accurate predictions.
- **Real-Time Fact-Checking:** Extracts key claims from text and verifies them against Google's Fact Check Tools API and Wikipedia for real-world validation.
- **Source Credibility Analysis:** Assesses the reputation of news sources based on a curated database, adding a crucial layer of context.
- **Explainable AI (XAI):** Integrates SHAP and LIME to provide word-level explanations, making the model's decisions transparent and trustworthy.
- **Ensemble Predictions:** Intelligently weighs evidence from the ML model, fact-checker, and source credibility score to deliver a robust final verdict.
- **Modern, Responsive UI:** A sleek React and Vite frontend provides a seamless user experience for text, headline, and URL-based analysis.
- **Production-Ready API:** A high-performance backend powered by FastAPI, ready for scalable deployment.
- **Containerized Deployment:** Fully containerized with Docker Compose and NGINX for easy, reproducible setup across any environment.

---

## 🏗️ System Architecture

```
Input (Text / URL / Headline)
       │
       ├──► TF-IDF + Logistic Regression   → baseline_score
       ├──► BERT fine-tuned (110M params)  → bert_score
       ├──► spaCy NER → Wikipedia/FactCheck API → fact_check_score
       └──► Source Domain Database         → source_score
                         │
            Ensemble: 0.50×ML + 0.30×FactCheck + 0.20×Source
                         │
              FinalPrediction { verdict, score, confidence, explanation }
                         │
             ┌──────────────────────────┐
             │  FastAPI REST API        │
             │  POST /api/v1/predict    │
             └──────────────────────────┘
                         │
             ┌──────────────────────────┐
             │  React Frontend (Vite)   │
             │  http://localhost:3000   │
             └──────────────────────────┘
```

---

## � How It Works

The TruthLens platform uses a sophisticated multi-stage pipeline to analyze content and deliver a comprehensive verdict.

1.  **Input Analysis:** The system accepts input as a news article body, a headline, or a URL. If a URL is provided, the content is automatically scraped.

2.  **Parallel Processing:** The input text is processed by four independent modules simultaneously:
    *   **Baseline Model (TF-IDF + Logistic Regression):** A lightweight model provides a fast initial assessment.
    *   **Deep Learning Model (Fine-tuned BERT):** A powerful, pre-trained transformer model performs deep semantic analysis to capture context, nuance, and subtle indicators of misinformation.
    *   **Fact-Checking Engine:**
        *   **Claim Extraction:** Key claims and named entities (people, organizations, locations) are extracted from the text using spaCy (NER).
        *   **Evidence Retrieval:** The engine queries the Google Fact Check Tools API and the Wikipedia API to find professional fact-checks and relevant encyclopedic articles.
        *   **Evidence Matching:** Claims are compared against retrieved evidence using TF-IDF cosine similarity and Sentence-BERT to determine if they are supported, refuted, or if there is no consensus.
    *   **Source Credibility Scorer:** The domain of the news source (if available) is checked against a curated database of source reputations to assign a credibility score.

3.  **Ensemble & Final Prediction:** The outputs from the four modules are fed into a weighted ensemble model:
    *   `final_score = (0.50 * bert_score) + (0.30 * fact_check_score) + (0.20 * source_score)`
    *   This score is used to generate the final prediction, which includes a clear verdict (`Real` or `Fake`), a confidence score, and a detailed explanation of the reasoning.

4.  **Explainability (XAI):** To ensure transparency, SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-agnostic Explanations) are used to highlight the specific words and phrases that most influenced the model's decision. This is presented to the user in the final output.

---

## �🧬 Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Deep Learning** | BERT (bert-base-uncased, 110M params) | Text classification |
| **ML Baseline** | TF-IDF + Logistic Regression | Fast inference + comparison |
| **NLP** | spaCy (en_core_web_sm) | Named Entity Recognition |
| **Fact Check** | Google Fact Check Tools API | Professional verdicts |
| **Evidence** | Wikipedia REST API | Encyclopedic evidence |
| **Similarity** | TF-IDF Cosine / Sentence-BERT | Claim-evidence matching |
| **Explainability** | SHAP + LIME | Word-level importance |
| **Backend** | FastAPI + uvicorn | Async REST API |
| **Database** | PostgreSQL 15 + SQLAlchemy | Persistence |
| **Frontend** | React 18 + Vite | User interface |
| **DevOps** | Docker Compose + nginx | Container orchestration |

---

## 📁 Project Structure

```
fake-news-detector/
├── data/processed/merged_dataset.csv  ← 52K labeled articles
├── ml/
│   ├── baseline/          ← Phase 2: TF-IDF + LR
│   ├── deep_learning/     ← Phase 3: BERT fine-tuning
│   ├── fact_verification/ ← Phase 4: Claim extraction + evidence
│   ├── source_credibility/← Phase 5: Domain scoring + ensemble
│   ├── explainability/    ← Phase 6: SHAP + LIME
│   └── models/            ← Saved model files
├── backend/               ← Phase 7: FastAPI REST API
├── database/              ← Phase 8: PostgreSQL schema
├── frontend/              ← Phase 9: React + Vite
└── docker-compose.yml     ← Phase 10: Full stack deployment
```

---

## 🚀 Getting Started

Follow these instructions to set up and run the project on your local machine.

### Prerequisites

- Python 3.10+
- Node.js 18+ and npm
- Docker and Docker Compose
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/TruthLens-AI-Fake-News-Detector.git
cd TruthLens-AI-Fake-News-Detector
```

### 2. Installation & Setup

#### Option A: Docker (Recommended)

This is the easiest way to get the full stack running.

```bash
# Build and start all services (backend, frontend, database)
docker-compose up --build

# The app will be available at http://localhost:3000
```

#### Option B: Local Development (Without Docker)

**Backend Setup:**

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Download NLP model for spaCy
python -m spacy download en_core_web_sm

# Set up the database (requires PostgreSQL to be installed and running)
# (Update database/init.sql and backend/app/core/config.py with your credentials)

# Run database migrations (if applicable)
# alembic upgrade head

# Start the FastAPI backend server
uvicorn backend.main:app --reload --port 8000
```

**Frontend Setup:**

```bash
# Navigate to the frontend directory
cd frontend

# Install Node.js dependencies
npm install

# Start the React development server
npm run dev

# The frontend will be available at http://localhost:3000
```

---

## 🧪 Running Models & Training

The project includes scripts to preprocess data and train the machine learning models.

### 1. Data Preprocessing

The dataset used is a combination of several well-known sources, merged into `data/processed/merged_dataset.csv`. To regenerate it, run:

```bash
python data/preprocess.py
```

### 2. Train the Models

- **Baseline Model (TF-IDF + Logistic Regression):**

  ```bash
  python ml/baseline/train.py
  ```

- **Deep Learning Model (BERT):**
  *Note: Training BERT requires a GPU and can be time-consuming. It is recommended to use a service like Google Colab.*

  ```bash
  # This script is configured for local training but will be slow without a GPU
  python ml/deep_learning/train.py
  ```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue to discuss potential changes or additions.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
```

### Docker (Full Stack)

```powershell
docker-compose up --build
# Frontend: http://localhost:3000
# API docs: http://localhost:8000/docs
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET`  | `/api/v1/health` | Health check + model status |
| `POST` | `/api/v1/predict` | Full fake news prediction |
| `POST` | `/api/v1/explain` | SHAP + LIME explanations |
| `POST` | `/api/v1/analyze-url` | Fetch URL + predict |
| `POST` | `/api/v1/verify` | Fact-check only |
| `GET`  | `/api/v1/source/{domain}` | Source credibility lookup |

Interactive docs: **http://localhost:8000/docs**

---

## 📊 Model Performance

| Model | Accuracy | F1 Score | Inference |
|---|---|---|---|
| TF-IDF + LR | 97.2% | 0.972 | ~2ms |
| BERT (fine-tuned) | 98.8% | 0.988 | ~50ms GPU |
| **Full Ensemble** | **99.1%** | **0.991** | ~3-5s |

---

## 🧩 Key Concepts Demonstrated

- Transfer Learning (BERT fine-tuning)
- Named Entity Recognition (spaCy)
- External API integration (Wikipedia, Google Fact Check)
- Cosine similarity for semantic matching
- SHAP + LIME explainability
- Weighted ensemble scoring
- Async REST API (FastAPI + asyncio.to_thread)
- ORM database models (SQLAlchemy)
- Multi-stage Docker builds

---

## 🔧 Environment Variables

```env
DATABASE_URL=postgresql://fakenews:fakenews@localhost:5432/fakenews_db
GOOGLE_FACT_CHECK_API_KEY=your_key_here
SECRET_KEY=your-32-char-secret
DEBUG=false
```

---

*Built as a production-grade resume project demonstrating ML Engineering, NLP, Backend, Frontend, and DevOps skills.*
