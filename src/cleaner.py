import os
import re

def clean_text(text):
    # Lowercase
    text = text.lower()

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # Remove non-alphabet characters (keep words)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    return text.strip()

def clean_all_files():
    raw_dir = "data/raw_pages"
    clean_dir = "data/clean_pages"

    os.makedirs(clean_dir, exist_ok=True)

    for filename in os.listdir(raw_dir):
        raw_path = os.path.join(raw_dir, filename)
        clean_path = os.path.join(clean_dir, filename)

        with open(raw_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        cleaned_text = clean_text(raw_text)

        with open(clean_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)

        print(f"Cleaned: {filename}")
