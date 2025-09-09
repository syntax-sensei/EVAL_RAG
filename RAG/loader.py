from langchain_community.document_loaders import Docx2txtLoader, PyMuPDFLoader
from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

#the loader should not rerun when retieval is run it is creating duplicates


def load_documents():
    loader_pdf = DirectoryLoader("../KB", glob="**/*.pdf", loader_cls=PyMuPDFLoader, show_progress=True)
    loader_docx = DirectoryLoader("../KB", glob="**/*.docx", loader_cls=Docx2txtLoader, show_progress=True)

    documents_pdf = loader_pdf.lazy_load()
    documents_docx = loader_docx.lazy_load()

    documents_pdf = list(documents_pdf)
    documents_docx = list(documents_docx)

    documents = documents_pdf + documents_docx

    for doc in documents:

        print(f"Document: {doc.metadata['source']}, Length: {len(doc.page_content)} characters")


    recursive_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    docs = recursive_splitter.split_documents(documents)

    print(f"Number of chunks: {len(docs)}")

    return docs

if __name__ == "__main__":
    docs = load_documents()

    
