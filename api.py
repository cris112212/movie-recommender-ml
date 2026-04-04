# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
api.py — Flask REST API for the movie recommendation system.

Two endpoints are exposed:

* POST /poster_predict
    Accepts raw PNG/JPEG bytes in the request body.
    Returns the top-5 movie poster paths whose MobileNet V3 embeddings are
    nearest to the query poster (Annoy angular distance).

* POST /description_predict
    Accepts a form with ``description`` (str) and ``radio`` (str).
    ``radio`` selects the embedding technique:
      - "Bag of words"  → TF-IDF vectorisation + BoW Annoy index
      - anything else   → DistilBERT hidden-state embedding + BARD Annoy index
    Returns the top-5 movie titles whose description embeddings are nearest.

Dependencies (loaded at startup):
    embeddings/rec_imdb.ann                    — MobileNet poster index (576-dim)
    embeddings/description_embeddings_bow.ann  — TF-IDF index (8 164-dim)
    embeddings/description_embeddings_bard.ann — DistilBERT index (768-dim)
    models/fitted_tfidf_vectorizer.pkl         — fitted TfidfVectorizer
    movie_poster_paths.csv                     — poster image paths
    movies_metadata.csv                        — TMDB movie metadata with 'title' column
"""

import io

import joblib
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from annoy import AnnoyIndex
from flask import Flask, jsonify, request
from PIL import Image
from transformers import DistilBertTokenizerFast

from bard import model as text_model
from posters_model import model as poster_model

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
poster_model.to(device)

app = Flask(__name__)
K = 5  # number of recommendations to return

# Poster path index (682 KB — committed to repo)
posters_df = pd.read_csv("./movie_poster_paths.csv")
posters_df = posters_df.apply(lambda x: "./" + x)

# Movie metadata — required only for the description endpoint
# Download from: https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset
text_df = pd.read_csv("./movies_metadata.csv", low_memory=False)

transform = transforms.Compose([transforms.ToTensor()])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.route("/poster_predict", methods=["POST"])
def poster_predict():
    """Recommend movies by visual similarity to an uploaded poster.

    Request body : raw image bytes (PNG or JPEG).
    Response     : JSON ``{"recommendations": [path, ...]}`` — top-K poster paths.
    """
    img_pil = Image.open(io.BytesIO(request.data)).convert("RGB")
    tensor = transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        query_vector = poster_model(tensor)[0].cpu().numpy()

    index = AnnoyIndex(576, "angular")
    index.load("./embeddings/rec_imdb.ann")
    indices = index.get_nns_by_vector(query_vector, K)

    recommended_paths = list(posters_df.iloc[indices]["path"])
    return jsonify({"recommendations": recommended_paths})


@app.route("/description_predict", methods=["POST"])
def description_predict():
    """Recommend movies by semantic similarity to a text description.

    Form fields:
        description (str) : free-text movie description.
        radio       (str) : "Bag of words" or any other value for DistilBERT.

    Response : JSON ``{"recommendations": [title, ...]}`` — top-K movie titles.
    """
    description = request.form["description"]
    technique = request.form["radio"]

    if technique == "Bag of words":
        tfidf = joblib.load("./models/fitted_tfidf_vectorizer.pkl")
        query_vector = tfidf.transform([description]).toarray()[0]

        index = AnnoyIndex(8164, "angular")
        index.load("./embeddings/description_embeddings_bow.ann")

    else:
        tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
        encoded = tokenizer(description, truncation=True, padding=True, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        mask = encoded["attention_mask"].to(device)

        with torch.no_grad():
            _, hidden_states, _ = text_model(input_ids, mask)

        # Use the [CLS] token from the last hidden layer as the sentence embedding
        query_vector = hidden_states[-1][:, 0, :].squeeze().cpu().numpy()

        index = AnnoyIndex(768, "angular")
        index.load("./embeddings/description_embeddings_bard.ann")

    indices = index.get_nns_by_vector(query_vector, K)
    recommended_titles = list(text_df.iloc[indices]["title"])
    return jsonify({"recommendations": recommended_titles})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)