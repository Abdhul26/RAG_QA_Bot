from fastapi import FastAPI
from pydantic import BaseModel
from src.embedder import generate_embedding
from src.vectorstore import search_faiss
from src.local_answer_generator import generate_answer_local

app = FastAPI(title="RAG QA Bot API")

# Request schema
class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
def ask_question(request: QueryRequest):
    query = request.query
    query_vec = generate_embedding(query)
    top_chunks = search_faiss(query_vec, top_k=3)
    answer = generate_answer_local(query, top_chunks)
    return {"answer": answer}
