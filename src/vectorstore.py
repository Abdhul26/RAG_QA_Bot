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


def search_faiss(query_vec, top_k=3):
    # Load index + metadata
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)

    query_vec = np.array([query_vec]).astype("float32")
    distances, indices = index.search(query_vec, top_k)

    results = []
    for i in indices[0]:
        chunk_file = metadata[i]
        path = os.path.join("data/chunks", chunk_file + ".txt")
        with open(path, "r", encoding="utf-8") as f:
            results.append(f.read())

    return results
