import uuid
from google import genai
from pypdf import PdfReader
import chromadb

THRESHOLD = 0.35
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
SYSTEM_PROMPT = ("You are NoteSensei, a great friend and a study assistant."
                 "Answer clearly and simply, like a good teacher."
                 "Keep answers short unless asked for detail.")

def make_client(api_key):
    return genai.Client(api_key=api_key)


def load_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text


def get_embedding(client, text):
    r = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return r.embeddings[0].values


def chunk_text(text, chunk_size=150, overlap=20):
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


def build_index(client, files):
    db = chromadb.EphemeralClient()
    collection = db.create_collection(
        name=f"notes_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )

    total = 0
    for f in files:
        chunks = chunk_text(load_pdf(f))
        if not chunks:
            continue
        collection.upsert(
            ids=[f"{f.name}_{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"source": f.name}] * len(chunks),
            embeddings=[get_embedding(client, c) for c in chunks],
        )
        total += len(chunks)

    if total == 0:
        raise ValueError("No text detected (Maybe it has scanned images).")
    return collection



def create_chat(client, history=None):
    return client.chats.create(
        model=CHAT_MODEL,
        config={"system_instruction": SYSTEM_PROMPT},
        history=history or [],
    )


def retrieve(client, collection, query):
    return collection.query(
        query_embeddings=[get_embedding(client, query)],
        n_results=3,
    )


def ask_jarvis(client, collection, chat, query):
    prompt = query

    if collection is not None:
        result = retrieve(client, collection, query)
        if result["distances"][0][0] <= THRESHOLD:
            context = "\n".join(result["documents"][0])
            prompt = f"Use this context if helpful.\ncontext: {context}\nquestion: {query}"

    return chat.send_message(prompt).text