import os
import streamlit as st
from dotenv import load_dotenv
from core import make_client, build_index, create_chat, ask_jarvis


load_dotenv()
st.set_page_config(page_title="NoteSensei", page_icon="📚")
st.title("📚 NoteSensei")
st.markdown("""
<style>
div[data-testid="stChatMessage"] {
    max-width: 80%;
    border-radius: 16px;
    padding: 0.5rem 1rem;
    margin-bottom: 0.5rem;
}
/* user: right side, hara bubble */
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    margin-left: auto;
    background: rgba(37, 211, 102, 0.15);
}
/* assistant: left side, grey bubble */
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
    margin-right: auto;
    background: rgba(128, 128, 128, 0.15);
}
</style>
""", unsafe_allow_html=True)


FREE_LIMIT = 10
MAX_FREE_PDFS = 4 
MAX_PDF_MB = 50
MAX_OCR_FREE = 5
MAX_OCR_OWN = 20


def default_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY")


if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.collection = None
    st.session_state.pdf_name = None
    st.session_state.count = 0
    st.session_state.active_key = None

s = st.session_state

# ---- API key ----

user_key = st.sidebar.text_input("Your AI API key (optional)", type="password")
st.sidebar.markdown("[Create your own free key](https://aistudio.google.com/apikey)")
using_own_key = bool(user_key.strip())
key = user_key.strip() if using_own_key else default_key()

if not key:
    st.error("API key not detected.")
    st.stop()

if key != s.active_key:
    s.active_key = key
    s.client = make_client(key)
    history = [{"role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}]} for m in s.messages]
    s.chat = create_chat(s.client, history)

if not using_own_key:
    st.sidebar.caption(f"Free questions left: {max(FREE_LIMIT - s.count, 0)}")



# ---- PDFs ----

uploaded = st.sidebar.file_uploader(
    "Upload your files (PDF, DOCX, PPTX, TXT, image)",
    type=["pdf", "txt", "md", "docx", "pptx", "jpg", "jpeg", "png"],
    accept_multiple_files=True,
)
names = [f.name for f in uploaded]
strict = st.sidebar.checkbox("Answer only from notes.")
force_ocr = st.sidebar.checkbox("Handwritten / scanned notes mode")

sig = (tuple(names), force_ocr)
if uploaded and sig != s.pdf_name:
    if not using_own_key and len(uploaded) > MAX_FREE_PDFS:
        st.sidebar.error(f"Max PDFs in free mode : {MAX_FREE_PDFS}. Use your own key or upload less pdf.")
    elif any(f.size > MAX_PDF_MB * 1024 * 1024 for f in uploaded):
        st.sidebar.error(f"Each PDF size should be less than {MAX_PDF_MB} MB")
    else:
        s.pdf_name = sig
        s.collection = None
        s.chat = create_chat(s.client)
        s.messages = []
        with st.spinner("Analyzing PDFs..."):
            try:
                limit = MAX_OCR_OWN if using_own_key else MAX_OCR_FREE
                s.collection, ocr_used, skipped = build_index(s.client, uploaded, limit, force_ocr)
                if ocr_used:
                    st.sidebar.info(f"{ocr_used} scanned/handwritten pages were read by NoteSensei.")
                if skipped:
                    st.sidebar.warning(f"{skipped} pages were skipped due to limit. Please use your own API key for proper usage.")
            except Exception as e:
                st.sidebar.error(str(e))



# ---- Chat ----

for m in s.messages:
    st.chat_message(m["role"]).write(m["content"])

query = st.chat_input("Write a message...")
if query:
    if not using_own_key and s.count >= FREE_LIMIT:
        st.warning("You have reached your free limit. Use your own API key in sidebar.")
        st.stop()

    st.chat_message("user").write(query)
    try:
        answer = ask_jarvis(s.client, s.collection, s.chat, query, strict)
        if not using_own_key:
            s.count += 1
    except Exception:
        answer = "Server is busy. Please try again in few minutes."
    st.chat_message("assistant").write(answer)

    s.messages.append({"role": "user", "content": query})
    s.messages.append({"role": "assistant", "content": answer})