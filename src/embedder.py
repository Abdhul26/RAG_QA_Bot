import os
import numpy as np
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embedding(text):
    return model.encode(text)


def embed_all_chunks():
    chunk_dir = "data/chunks"
    embed_dir = "embeddings"

    os.makedirs(embed_dir, exist_ok=True)

    for filename in os.listdir(chunk_dir):
        with open(os.path.join(chunk_dir, filename), "r", encoding="utf-8") as f:
            chunk_text = f.read()

        embedding = generate_embedding(chunk_text)

        embed_path = os.path.join(embed_dir, filename + ".npy")
        np.save(embed_path, embedding)

        print(f"Embedded: {filename}")
