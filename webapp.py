# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
webapp.py — Gradio web interface for the movie recommendation system.

Sends user inputs (poster image + description) to the Flask API and displays
the top-5 recommended movie posters alongside the top-5 matching titles.

The API base URL is read from the environment variable ``API_URL`` (default:
``http://annoy-db:5000`` for Docker Compose) so the same image works for both
local runs and containerised deployments.

Usage::

    # Local development (start api.py first on port 5000)
    API_URL=http://localhost:5000 python webapp.py

    # Docker Compose (default URL matches the service name in docker-compose.yml)
    python webapp.py
"""

import io
import os

import gradio as gr
import numpy as np
import requests
from PIL import Image

API_URL = os.getenv("API_URL", "http://annoy-db:5000")


def recommend_movie(image: np.ndarray, radio: str, description: str):
    """Call the recommendation API and return poster images + movie titles.

    Parameters
    ----------
    image       : numpy array (H, W, 3) — the uploaded movie poster.
    radio       : embedding technique, "Bag of words" or "BARD".
    description : free-text description of the desired movie.

    Returns
    -------
    list of 5 poster arrays followed by 5 title strings (10 outputs total).
    """
    # --- Poster-based recommendations ---
    pil_image = Image.fromarray(image.astype("uint8"))
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")

    response = requests.post(f"{API_URL}/poster_predict", data=buf.getvalue(), timeout=30)
    response.raise_for_status()
    poster_paths = response.json()["recommendations"]

    recommended_posters = [np.array(Image.open(p)) for p in poster_paths]

    # --- Description-based recommendations ---
    response = requests.post(
        f"{API_URL}/description_predict",
        data={"radio": radio, "description": description},
        timeout=30,
    )
    response.raise_for_status()
    recommended_titles = response.json()["recommendations"]

    return recommended_posters + recommended_titles


if __name__ == "__main__":
    radio_input = gr.inputs.Radio(["Bag of words", "BARD"], label="Embedding technique:")
    text_input = gr.inputs.Textbox(placeholder="Enter a movie description", label="Description")

    gr.Interface(
        fn=recommend_movie,
        inputs=["image", radio_input, text_input],
        outputs=["image"] * 5 + [gr.outputs.Textbox() for _ in range(5)],
        live=True,
        title="Movie Recommender",
        description=(
            "Upload a movie poster and enter a description. "
            "The system returns the 5 most visually similar posters "
            "and the 5 best description matches."
        ),
    ).launch(server_name="0.0.0.0", server_port=7860, debug=True, share=True)