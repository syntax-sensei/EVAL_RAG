from fastapi import FastAPI, File, UploadFile
from RAG.loader import load_documents
from RAG.embed import embed_documents
from RAG.retrieval import retrieve_answer

app = FastAPI()

# POST /documents/upload     # Upload and process documents
# GET /documents/           # List processed documents
# POST /query              # RAG queries
# GET /health             # System status

@app.post("/uploadfile/")
async def create_upload_file(file: bytes = File(...)):
    return {"file_size": len(file)}

@app.get("/documents/")
async def list_documents():
    docs = load_documents()
    doc_names = [doc['name'] for doc in docs]
    return {"number_of_documents": len(docs), "document_names": doc_names}


@app.post("/query/")
async def query_rag(query: str):
    docs = load_documents()
    vector_store = embed_documents(docs)
    answer = retrieve_answer(query, vector_store)
    return {"query": query, "answer": answer}

@app.get("/health/")
async def health_check():
    return {"status": "ok"}


