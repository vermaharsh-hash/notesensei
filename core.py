import uuid
from google import genai
from pypdf import PdfReader
import chromadb
import io
from pypdf import PdfReader, PdfWriter
from google.genai import types
from docx import Document
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

THRESHOLD = 0.35
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
SYSTEM_PROMPT = ("You are NoteSensei, a great friend and a study assistant."
                 "Answer clearly and simply, like a good teacher."
                 "Keep answers short unless asked for detail.")

def make_client(api_key):
    return genai.Client(api_key=api_key)


OCR_PROMPT = ("Transcribe all the text (handwritten or printed) in this file as plain text. "
              "Do NOT use LaTeX, markdown or special formatting. "
              "Write math in simple text (like n x n, 2^r). "
              "For each diagram, table or drawing, write one short line like [Diagram: description]. "
              "Keep Hindi/English words as written. Output only the text.")
MIN_TEXT_CHARS = 30


def ocr_bytes(client, data, mime):
    part = types.Part.from_bytes(data=data, mime_type=mime)
    chat = client.chats.create(model=CHAT_MODEL)
    return chat.send_message([part, OCR_PROMPT]).text


def ocr_page(client, page):
    writer = PdfWriter()
    writer.add_page(page)
    buf = io.BytesIO()
    writer.write(buf)
    return ocr_bytes(client, buf.getvalue(), "application/pdf")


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


def load_txt(file):
    return file.getvalue().decode("utf-8", errors="ignore")


MIN_IMG_BYTES = 10_000
OK_MIMES = ("image/png", "image/jpeg", "image/webp")


def ocr_embedded(client, blob, mime, ocr_left):
    if mime not in OK_MIMES or len(blob) < MIN_IMG_BYTES:
        return "", 0, 0
    if ocr_left < 1:
        return "", 0, 1
    return ocr_bytes(client, blob, mime), 1, 0


def load_docx(client, file, ocr_left):
    doc = Document(io.BytesIO(file.getvalue()))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))

    used, skipped = 0, 0
    for rel in doc.part.rels.values():
        if "image" in rel.reltype:
            t, u, sk = ocr_embedded(client, rel.target_part.blob,
                                    rel.target_part.content_type, ocr_left - used)
            used += u
            skipped += sk
            if t:
                parts.append(t)
    return "\n".join(parts), used, skipped


def load_pptx(client, file, ocr_left):
    prs = Presentation(io.BytesIO(file.getvalue()))
    parts, used, skipped = [], 0, 0
    for n, slide in enumerate(prs.slides, start=1):
        parts.append(f"Slide {n}:")
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    t, u, sk = ocr_embedded(client, shape.image.blob,
                                            shape.image.content_type, ocr_left - used)
                except Exception:
                    continue
                used += u
                skipped += sk
                if t:
                    parts.append(t)
    return "\n".join(parts), used, skipped


def load_image(client, file, ext, ocr_left):
    if ocr_left < 1:
        return "", 0, 1
    mime = "image/png" if ext == "png" else "image/jpeg"
    return ocr_bytes(client, file.getvalue(), mime), 1, 0


def load_file(client, file, ocr_left, force_ocr=False):
    ext = file.name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return load_pdf(client, file, ocr_left, force_ocr)
    if ext in ("txt", "md"):
        return load_txt(file), 0, 0
    if ext == "docx":
        return load_docx(client, file, ocr_left)
    if ext == "pptx":
        return load_pptx(client, file, ocr_left)
    if ext in ("jpg", "jpeg", "png"):
        return load_image(client, file, ext, ocr_left)
    raise ValueError(f"'{file.name}' file format not supported.")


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
        text, used, sk = load_file(client, f, max_ocr_pages - ocr_used, force_ocr)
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
        raise ValueError("Could not fetch text from provided Files.")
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