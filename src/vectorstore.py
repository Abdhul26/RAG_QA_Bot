import faiss
import numpy as np
import os
import pickle

# Path for saving index + metadata
INDEX_PATH = "embeddings/faiss_index.index"
META_PATH = "embeddings/faiss_meta.pkl"


def build_faiss_index():
    embed_dir = "embeddings"
    embedding_files = [f for f in os.listdir(embed_dir) if f.endswith(".npy")]

    embeddings = []
    metadata = []

    for f in embedding_files:
        path = os.path.join(embed_dir, f)
        vec = np.load(path).astype("float32")
        embeddings.append(vec)

        # Store corresponding chunk text path
        metadata.append(f.replace(".npy", "").replace(".txt", ""))

    embeddings = np.vstack(embeddings)  # shape: (num_chunks, dim)
    dim = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatL2(dim)  # L2 distance
    index.add(embeddings)

    # Save index and metadata
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print(f"FAISS index built with {len(metadata)} chunks")

