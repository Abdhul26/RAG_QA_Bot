import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Use a small public model for CPU-friendly text generation
MODEL_NAME = "google/flan-t5-small"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Move model to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def generate_answer_local(query, retrieved_chunks, max_new_tokens=200):
    """
    Generate an answer to the query based only on the retrieved chunks.

    Args:
        query (str): The user question
        retrieved_chunks (list[str]): List of relevant text chunks
        max_new_tokens (int): Max tokens to generate

    Returns:
        str: Answer text
    """
    # Combine context
    context = "\n".join(retrieved_chunks)
    prompt = f"Answer the question based ONLY on the following context:\n{context}\n\nQuestion: {query}\nAnswer:"

    # Encode input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Generate output
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # deterministic output
        early_stopping=True
    )

    # Decode output
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Remove the prompt from output (if it appears)
    return answer.replace(prompt, "").strip()
