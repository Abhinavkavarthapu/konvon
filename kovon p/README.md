---
title: BrightCart Support Bot
emoji: 🛍️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: gradio_app.py
pinned: false
---

# Context-Aware Customer Support RAG Bot

Small RAG chatbot for customer support. It answers questions from a company FAQ doc,
but also personalizes the answer using the customer's name and membership tier, which
it looks up from a SQLite database.

Stack: Python, LangChain, Groq (`llama3-8b-8192`), SQLite, Chroma, and a local
HuggingFace embedding model (so embeddings are free/local, only the actual answer
generation hits an API).

## Files

- `app.py` - the chatbot itself, run this to chat
- `ingest.py` - builds the vector store from company_faq.txt
- `create_db.py` - creates and seeds users.db
- `company_faq.txt` - the knowledge base
- `requirements.txt`
- `.env.example`

`users.db` and `chroma_db/` get created when you run the setup scripts, they're not
checked in.

## Setup

```bash
python -m venv venv
source venv/bin/activate   # venv\Scripts\activate on windows
pip install -r requirements.txt
```

Copy the env file and drop in your Groq key:

```bash
cp .env.example .env
```

```
GROQ_API_KEY=your_actual_key
```

Free key here if you don't have one: https://console.groq.com

Note: the first time you run `ingest.py` it'll download the embedding model
(`all-MiniLM-L6-v2`, ~90mb). That part's free, no API key needed for it.

## Running it

```bash
python create_db.py     # sets up users.db
python ingest.py        # chunks + embeds the FAQ, builds chroma_db/
python app.py            # chat loop
```

`app.py` will just keep asking for a `user_id` and a `question` until you type
`quit`. Example:

```
user_id: 101
question: What is the refund policy?

> Hi Riya, as a Gold member you get an extended 45-day refund window...
```

## Sample users (in users.db)

| user_id | name | tier |
|---|---|---|
| 101 | Riya Sharma | Gold |
| 102 | Aman Verma | Silver |
| 103 | Neha Iyer | Platinum |

## Test cases from the brief

1. `101` + "What is the refund policy?" → should reference the Gold-tier refund window
2. `103` + "Do I get premium customer support?" → should reference Platinum premium support rules
3. `999` + "What are my benefits?" → `User not found. Please enter a valid user_id.`
4. `102` + "Can I cancel my account?" → answers only from the cancellation section

## Error handling

- Bad `user_id` → prints the not-found message instead of crashing
- Nothing relevant in the vector store → falls back to "I do not have enough information..."
  rather than letting the model guess (chunks below a relevance-score cutoff just get dropped
  before they reach the prompt)
- No `GROQ_API_KEY` set → clear message telling you to set it, not a stack trace
- Groq API errors / rate limits → caught, printed as a normal message

## FastAPI version (optional)

`answer_query(user_id, user_query)` in app.py is just a normal function, so if you'd
rather have an HTTP endpoint instead of the terminal loop:

```python
from fastapi import FastAPI
from app import answer_query, UserNotFoundError, MissingAPIKeyError

api = FastAPI()

@api.get("/chat")
def chat(user_id: int, query: str):
    try:
        return {"answer": answer_query(user_id, query)}
    except (UserNotFoundError, MissingAPIKeyError) as e:
        return {"error": str(e)}
```

Run with `uvicorn api:api --reload`.

## Notes

- Re-run `ingest.py` any time you change `company_faq.txt`.
- The prompt tells the model to only use the given context and admit when it doesn't know
  - keeps it from making stuff up.
- The brief asks for `llama3-8b-8192`, but Groq decommissioned that model, so `app.py` uses
  `openai/gpt-oss-20b` instead (currently the active small/fast model on Groq as of mid-2026).
  Groq keeps a running list of deprecations at https://console.groq.com/docs/deprecations -
  if you get a `BadRequestError` mentioning `model_decommissioned`, check that page and swap
  `GROQ_MODEL` in `app.py` to whatever's current.
