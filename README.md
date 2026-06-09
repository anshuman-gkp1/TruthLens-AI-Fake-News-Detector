# 🔎 TruthLens — AI-Powered Fake News Detection Platform

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react)](https://react.dev)
[![BERT](https://img.shields.io/badge/BERT-110M%20params-orange?logo=huggingface)](https://huggingface.co)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)](https://docker.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-336791?logo=postgresql)](https://postgresql.org)

> A production-grade, end-to-end AI platform for detecting fake news and verifying factual claims — combining deep learning, NLP, real-time fact checking, and source credibility analysis.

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

## 🧬 Technology Stack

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

## 🚀 Quick Start

### Development (No Docker)

```powershell
# Install ML dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Train models
python ml/baseline/train.py
python ml/deep_learning/train.py   # Use Colab for GPU

# Start backend
uvicorn backend.main:app --reload --port 8000

# Start frontend (new terminal)
cd frontend && npm install && npm run dev
# Open http://localhost:3000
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
