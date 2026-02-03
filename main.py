from src.crawler import crawl_website
from src.cleaner import clean_all_files
from src.chunker import chunk_all_files
from src.embedder import embed_all_chunks
from src.vectorstore import build_faiss_index, search_faiss
from src.embedder import model, generate_embedding
from src.local_answer_generator import generate_answer_local

if __name__ == "__main__":
    # 1️⃣ Crawl + clean + chunk + embed + build FAISS
    crawl_website("https://httpbin.org", max_pages=3)
    clean_all_files()
    chunk_all_files()
    embed_all_chunks()
    build_faiss_index()

    # 2️⃣ Query + Retrieval + Answer Generation
    query = "What is httpbin.org?"
    query_vec = generate_embedding(query)
    top_chunks = search_faiss(query_vec, top_k=3)

    answer = generate_answer_local(query, top_chunks)
    print("Answer:")
    print(answer)
