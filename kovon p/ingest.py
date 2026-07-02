# ingest.py
# Reads company_faq.txt, chunks it, embeds it locally, dumps it into Chroma.
# Re-run this whenever the FAQ text changes.

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).parent
FAQ_PATH = BASE_DIR / "company_faq.txt"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "company_faq"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_and_split_documents():
    if not FAQ_PATH.exists():
        raise FileNotFoundError(f"can't find {FAQ_PATH} - is company_faq.txt in the project root?")

    loader = TextLoader(str(FAQ_PATH), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"split {FAQ_PATH.name} into {len(chunks)} chunks")
    return chunks


def build_vector_store(chunks):
    # first run downloads the model weights, ~90mb, after that it's cached
    print(f"loading embedding model ({EMBEDDING_MODEL_NAME})...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    print(f"embedding + writing to {PERSIST_DIR}...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )
    print("done")
    return vector_store


if __name__ == "__main__":
    chunks = load_and_split_documents()
    build_vector_store(chunks)
    print("vector store ready, you can run app.py now")
