import os
from dotenv import load_dotenv
from google.genai import types
from core import make_client, CHAT_MODEL

load_dotenv()
client = make_client(os.getenv("GEMINI_API_KEY"))

with open("hand", "rb") as f:
    data = f.read()

part = types.Part.from_bytes(data=data, mime_type="image/jpeg")

chat = client.chats.create(model=CHAT_MODEL)
reply = chat.send_message([
    part,
    "Transcribe all the handwritten text in this document as plain text. "
    "Do NOT use LaTeX, markdown or special formatting. Write math in simple text (like n x n, 2^r). "
    "For each diagram, table or drawing, write one short line like [Diagram: description]. "
    "Keep Hindi/English words as written. Output only the text."
])
print(reply.text)
