# app.py
# Terminal chatbot for the customer support RAG assignment.
# Pulls FAQ context from Chroma, user info from SQLite, and gets the
# actual answer from Groq (llama3-8b-8192).
#
# Usage: python app.py  (make sure you've run create_db.py + ingest.py first)

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "users.db"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "company_faq"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# NOTE: the assignment brief specifies llama3-8b-8192, but Groq decommissioned
# that model (and its originally-recommended replacement, llama-3.1-8b-instant,
# was deprecated again in June 2026). Using the current active small model instead.
# If llama3-8b-8192 ever comes back or you're on a plan that still has access,
# just change this back.
GROQ_MODEL = "openai/gpt-oss-20b"

TOP_K = 4
# below this score we just don't trust the chunk enough to hand it to the LLM
RELEVANCE_THRESHOLD = 0.2

FALLBACK_MESSAGE = "I do not have enough information in the provided knowledge base to answer this."

PROMPT_TEMPLATE = """You are an AI customer support assistant.

You are speaking with:
Name: {name}
Membership Tier: {membership_tier}

Answer the user's question using only the context provided below.

If the answer is not available in the context, say:
"I do not have enough information in the provided knowledge base to answer this."

Context:
{retrieved_chunks}

User Question:
{user_query}

Answer:"""


class UserNotFoundError(Exception):
    pass


class MissingAPIKeyError(Exception):
    pass


def get_user(user_id: int):
    if not DB_PATH.exists():
        raise FileNotFoundError(f"users.db not found at {DB_PATH} — run create_db.py first")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, name, membership_tier FROM users WHERE user_id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()

    if row is None:
        raise UserNotFoundError("User not found. Please enter a valid user_id.")

    return {"user_id": row[0], "name": row[1], "membership_tier": row[2]}


def load_vector_store():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    if not PERSIST_DIR.exists():
        raise FileNotFoundError(f"No vector store at {PERSIST_DIR} — run ingest.py first")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )


def retrieve_context(vector_store, query, k=TOP_K):
    try:
        results = vector_store.similarity_search_with_relevance_scores(query, k=k)
    except Exception:
        # some vector store backends don't support relevance scores, fall back to plain search
        results = [(doc, 1.0) for doc in vector_store.similarity_search(query, k=k)]

    good_chunks = [doc.page_content for doc, score in results if score >= RELEVANCE_THRESHOLD]
    if not good_chunks:
        return "", False

    return "\n\n---\n\n".join(good_chunks), True


def build_prompt(name, membership_tier, context, user_query):
    return PROMPT_TEMPLATE.format(
        name=name,
        membership_tier=membership_tier,
        retrieved_chunks=context,
        user_query=user_query,
    )


def call_groq(prompt):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not set. Add it to your .env file (see .env.example)."
        )

    from langchain_groq import ChatGroq

    llm = ChatGroq(model=GROQ_MODEL, api_key=api_key, temperature=0)
    response = llm.invoke(prompt)
    return response.content.strip()


def answer_query(user_id, user_query):
    """Runs the full pipeline for one question and returns the answer text."""
    user = get_user(user_id)

    vector_store = load_vector_store()
    context, has_context = retrieve_context(vector_store, user_query)

    if not has_context:
        return FALLBACK_MESSAGE

    prompt = build_prompt(user["name"], user["membership_tier"], context, user_query)

    try:
        return call_groq(prompt)
    except MissingAPIKeyError:
        raise
    except Exception as exc:
        # rate limits, network hiccups, whatever - don't let it crash the loop
        return f"Sorry, something went wrong talking to the model ({exc.__class__.__name__}). Try again in a bit."


def run_cli():
    print("BrightCart Support Bot - type 'quit' to exit\n")

    while True:
        user_id_raw = input("user_id: ").strip()
        if user_id_raw.lower() in ("quit", "exit"):
            break

        try:
            user_id = int(user_id_raw)
        except ValueError:
            print("that's not a number, try again")
            continue

        user_query = input("question: ").strip()
        if user_query.lower() in ("quit", "exit"):
            break
        if not user_query:
            continue

        try:
            print("\n>", answer_query(user_id, user_query), "\n")
        except UserNotFoundError as exc:
            print(exc)
        except MissingAPIKeyError as exc:
            print(f"config error: {exc}")
        except FileNotFoundError as exc:
            print(f"setup error: {exc}")
        except Exception as exc:
            print(f"unexpected error: {exc}")


if __name__ == "__main__":
    run_cli()
