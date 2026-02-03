import os
def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)

        start = end - overlap  # move forward with overlap

    return chunks


def chunk_all_files():
    clean_dir = "data/clean_pages"
    chunk_dir = "data/chunks"

    os.makedirs(chunk_dir, exist_ok=True)

    for filename in os.listdir(clean_dir):
        with open(os.path.join(clean_dir, filename), "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            chunk_filename = f"{filename}_chunk_{i}.txt"
            with open(os.path.join(chunk_dir, chunk_filename), "w", encoding="utf-8") as cf:
                cf.write(chunk)

        print(f"Chunked {filename} into {len(chunks)} chunks")
