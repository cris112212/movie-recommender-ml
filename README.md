# Movie Recommender — Vision + NLP Dual-Input System

A content-based movie recommendation system that accepts either a **poster image** or a **text description** and returns the 5 most similar movies from the TMDB dataset. Built with PyTorch, DistilBERT, MobileNet V3, Annoy, Flask, and Gradio — deployed as two Docker containers.

---

## How It Works

```
User input
   │
   ├─ Poster image  ──► MobileNet V3 (576-dim embedding)  ─┐
   │                                                        ├──► Annoy ANN search ──► Top-5 results
   └─ Description   ──► TF-IDF (8 164-dim)                ─┘
                    └──► DistilBERT CLS token (768-dim)   ─────► Annoy ANN search ──► Top-5 results
```

### Embedding Techniques

| Input | Technique | Dimensionality | Index |
|-------|-----------|---------------|-------|
| Movie poster | MobileNet V3 Small (ImageNet) feature extractor | 576 | `rec_imdb.ann` |
| Description (BoW) | TF-IDF vectoriser with Snowball stemming | 8 164 | `description_embeddings_bow.ann` |
| Description (BARD) | Fine-tuned DistilBERT — last hidden [CLS] token | 768 | `description_embeddings_bard.ann` |

All nearest-neighbour searches use **Annoy** (Approximate Nearest Neighbours Oh Yeah) with angular distance, giving sub-millisecond query time at scale.

---

## Architecture

```
┌─────────────────────────────────┐     HTTP POST      ┌──────────────────────────────────┐
│        Gradio Web App           │ ─────────────────► │        Flask REST API             │
│        webapp.py                │                    │        api.py                    │
│        Port 7860                │ ◄───────────────── │        Port 5000                 │
└─────────────────────────────────┘     JSON response  │                                  │
                                                        │  /poster_predict                 │
                                                        │    MobileNet V3 → Annoy search   │
                                                        │                                  │
                                                        │  /description_predict            │
                                                        │    TF-IDF or DistilBERT → Annoy  │
                                                        └──────────────────────────────────┘
```

---

## Quickstart with Docker

```bash
# 1. Place required data files (see Data Setup below)
# 2. Build and start both services
docker compose up --build

# Gradio UI: http://localhost:7860
# Flask API: http://localhost:5000
```

---

## Manual Setup

```bash
pip install -r requirements.txt

# Start the API server
python api.py

# In a second terminal, set the API URL for local development
API_URL=http://localhost:5000 python webapp.py
```

---

## Data Setup

The following large files are **not committed** to the repo. Download them and place them as shown:

### 1. Movie metadata CSV
Download `movies_metadata.csv` from the [TMDB Movie Metadata dataset on Kaggle](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) and place it at the repo root.

### 2. MobileNet V3 weights
```python
import torchvision.models as models, torch
m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
torch.save(m.state_dict(), "models/mobilenet.pth")
```

### 3. Annoy indexes and DistilBERT weights
Rebuild them by running all cells in `notebooks/development_notebook.ipynb`. This will:
- Embed all posters with MobileNet → build `embeddings/rec_imdb.ann`
- Vectorise all descriptions with TF-IDF → build `embeddings/description_embeddings_bow.ann`
- Embed all descriptions with DistilBERT → build `embeddings/description_embeddings_bard.ann`
- Save `models/distilbert_model_weights.pth`

---

## Project Structure

```
movie-recommender-ml/
├── api.py                    ← Flask REST API (two endpoints)
├── webapp.py                 ← Gradio web interface
├── posters_model.py          ← MobileNet V3 feature extractor
├── bard.py                   ← DistilBERT wrapper (BertClf)
├── stem_tokenizer.py         ← NLTK Snowball tokenizer for TF-IDF
├── docker-compose.yml        ← Two-service orchestration
├── Dockerfile-api            ← API container
├── Dockerfile-webapp         ← Web app container
├── requirements.txt
├── models/
│   └── fitted_tfidf_vectorizer.pkl   ← Committed (232 KB)
├── embeddings/               ← .ann files (gitignored — rebuild from notebook)
└── notebooks/
    └── development_notebook.ipynb    ← Full model training and indexing pipeline
```

---

## Tech Stack

| Component | Library / Tool |
|-----------|---------------|
| Deep learning | PyTorch 2.0, torchvision |
| NLP | HuggingFace Transformers (DistilBERT) |
| Text preprocessing | NLTK (Snowball stemmer), scikit-learn (TF-IDF) |
| ANN search | Annoy |
| REST API | Flask |
| Web UI | Gradio |
| Containerisation | Docker, Docker Compose |

---

## Background

Developed for the **AI Frameworks** course (3rd year). The project explores and compares three approaches to content-based recommendation: classical sparse vectors (TF-IDF), dense vision embeddings (CNNs), and contextual language models (transformers).