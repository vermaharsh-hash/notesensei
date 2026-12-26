import uuid
from google import genai
from pypdf import PdfReader
import chromadb
import io
from pypdf import PdfReader, PdfWriter
from google.genai import types

THRESHOLD = 0.35
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
SYSTEM_PROMPT = ("You are NoteSensei, a great friend and a study assistant."
                 "Answer clearly and simply, like a good teacher."
                 "Keep answers short unless asked for detail.")

def make_client(api_key):
    return genai.Client(api_key=api_key)


OCR_PROMPT = ("Transcribe all the handwritten text in this document as plain text. "
              "Do NOT use LaTeX, markdown or special formatting. "
              "Write math in simple text (like n x n, 2^r). "
              "For each diagram, table or drawing, write one short line like [Diagram: description]. "
              "Keep Hindi/English words as written. Output only the text.")
MIN_TEXT_CHARS = 30


def ocr_page(client, page):
    writer = PdfWriter()
    writer.add_page(page)
    buf = io.BytesIO()
    writer.write(buf)
    part = types.Part.from_bytes(data=buf.getvalue(), mime_type="application/pdf")
    chat = client.chats.create(model=CHAT_MODEL)
    return chat.send_message([part, OCR_PROMPT]).text


def load_pdf(client, file, ocr_left, force_ocr=False):
    reader = PdfReader(file)
    text, used, skipped = "", 0, 0
    for page in reader.pages:
        t = (page.extract_text() or "").strip()
        if needs_ocr(page, t, force_ocr):
            if used < ocr_left:
                t = ocr_page(client, page)
                used += 1
            else:
                skipped += 1
        text += t + "\n"
    return text, used, skipped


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


def build_index(client, files, max_ocr_pages=5, force_ocr=False):
    db = chromadb.EphemeralClient()
    collection = db.create_collection(
        name=f"notes_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )

    total, ocr_used, skipped = 0, 0, 0
    for f in files:
        text, used, sk = load_pdf(client, f, max_ocr_pages - ocr_used, force_ocr)
        ocr_used += used
        skipped += sk
        chunks = chunk_text(text)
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
        raise ValueError("Could not fetch text from PDF.")
    return collection, ocr_used, skipped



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


def ask_jarvis(client, collection, chat, query, strict=False):
    prompt = query

    if collection is not None:
        result = retrieve(client, collection, query)
        if result["distances"][0][0] <= THRESHOLD:
            context = "\n".join(result["documents"][0])
            prompt = f"Use this context if helpful.\ncontext: {context}\nquestion: {query}"
        elif strict:
            return "Could not find anything related to this question in the provided notes."
        else:
            prompt = ("(This was NOT found in the user's notes. Start your reply with "
                      "'Ye tumhari notes mein nahi mila, general knowledge se:' and then answer briefly.)\n"
                      + query)

    return chat.send_message(prompt).text


def needs_ocr(page, text, force):
    if force:
        return True
    if len(text) < MIN_TEXT_CHARS:
        return True
    try:
        has_images = len(page.images) > 0
    except Exception:
        has_images = False
    return has_images and len(text) < 500