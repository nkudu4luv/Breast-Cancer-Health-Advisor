# Breast Health Advisor

An educational Streamlit app that retrieves passages from a persistent ChromaDB
knowledge base and uses OpenAI embeddings and GPT-4o-mini to answer questions with
document references. It does not diagnose disease or replace a qualified clinician.

## Run locally

1. If needed, create a project virtual environment with `py -3.13 -m venv .venv`.
2. Install dependencies into that environment with
   `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Add `OPENAI_API_KEY` to a `.env` file beside `app.py`. Optionally set
   `CHAT_MODEL` and `EMBED_MODEL`; defaults are `gpt-4o-mini` and
   `text-embedding-3-small`.
4. Start the app with
   `.\.venv\Scripts\python.exe -m streamlit run app.py`.

Use the virtual environment's Python for both installation and startup. Running a
globally installed `streamlit` command can select a different Python interpreter and
load incompatible dependencies such as an older Protobuf runtime.

The bundled `knowledge_base.json` is indexed on the first question. ChromaDB data is
persisted in `chroma_db/`. The bundled passages are educational prototype content, official clinical guidance; have sources reviewed by a qualified clinician.

## Offline FAQ

The 12 common questions in `intent_base.json` are matched locally and answered without
connecting to OpenAI or ChromaDB. Matching is exact after case and punctuation
normalization, with explicit aliases for common phrasings. Unmatched questions still
require the configured OpenAI and ChromaDB services.

## Add documents

Open **Documents** and upload UTF-8 `.txt` files or `.json` files. JSON can contain a
single document, a list, or an object with a `documents` list. Each document requires
`text` or `content`; optional fields are `title`, `section`, `publisher`, `doc_type`,
`year`, and `reference_urls`.

Text is cleaned and split into overlapping passages before indexing. Re-uploading a
file with the same name replaces that file's passages. Keep source material reviewed,
and do not upload personal or identifiable health information.

## Structured risk discussion

The separate **Risk assessment** checklist helps users organize information to discuss
with a clinician. It does not calculate a risk score, make a diagnosis, or rule out
disease. Answers remain in the active Streamlit session and are not added to chat
history or ChromaDB.

## Safety

Responses are grounded in retrieved knowledge-base passages. When the source material
does not answer a question, the assistant should say so instead of inventing facts.
New or persistent breast changes should be assessed promptly by a qualified clinician.
This tool cannot determine their cause.
