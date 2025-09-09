from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from loader import load_documents

load_dotenv()

def embed_documents(docs):
    embeddings = OpenAIEmbeddings()
    vector_store = Chroma( collection_name="demo", embedding_function=embeddings, persist_directory="./chroma_db")
    vector_store.add_documents(docs)
    print(f"Embedded {len(docs)} documents.")

    return vector_store

if __name__ == "__main__":
    embed_documents(docs)


