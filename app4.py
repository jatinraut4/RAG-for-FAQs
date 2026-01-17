import streamlit as st
import chromadb
import os
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# -----------------------------
# App Config
# -----------------------------
st.set_page_config(
    page_title="Nepali Hospital Chatbot",
    layout="wide"
)

st.title("🏥 Nepali Hospital Chatbot (Nepali FAQ Assistant)")
st.write("LaBSE + ChromaDB + Gemini (RAG-based QA)")

# -----------------------------
# Configure Gemini API
# -----------------------------
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# -----------------------------
# Load FAQ TXT
# -----------------------------
@st.cache_resource
def load_faq_txt(file_path="faq2.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

faq_text = load_faq_txt()

# -----------------------------
# Chunking Function
# -----------------------------
def chunk_text(text, chunk_size=100, overlap=20):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

chunks = chunk_text(faq_text)

# -----------------------------
# Load LaBSE Embedding Model
# -----------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/LaBSE")

embedding_model = load_embedding_model()

# -----------------------------
# Initialize ChromaDB with chunks
# -----------------------------
@st.cache_resource
def init_chroma(chunks):
    client = chromadb.Client()
    collection = client.create_collection(name="faq_collection")
    for i, chunk in enumerate(chunks):
        embedding = embedding_model.encode(chunk).tolist()
        collection.add(
            ids=[str(i)],
            documents=[chunk],
            embeddings=[embedding]
        )
    return collection

collection = init_chroma(chunks)

# -----------------------------
# Retrieval Function
# -----------------------------
def retrieve_chunks(query, k=3):
    query_embedding = embedding_model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    return results["documents"][0] if results["documents"] else []

# -----------------------------
# Load Gemini Model
# -----------------------------
@st.cache_resource
def load_gemini():
    return genai.GenerativeModel("gemini-2.5-flash")

gemini_model = load_gemini()

# -----------------------------
# Gemini Answer Generation
# -----------------------------
def generate_answer_gemini(context, question, memory=[]):
    memory_text = "\n".join(
        [f"User: {m['user']}\nAssistant: {m['assistant']}" for m in memory[-5:]]
    )
    prompt = f"""
तपाईं अस्पतालको AI assistant हुनुहुन्छ।
तल दिइएको FAQ जानकारी प्रयोग गरेर मात्र उत्तर दिनुहोस्।
यदि उत्तर उपलब्ध छैन भने "माफ गर्नुहोस्, जानकारी उपलब्ध छैन।" भन्नुहोस्।

पूर्वको कुराकानी:
{memory_text}

FAQ जानकारी:
{context}

प्रश्न:
{question}

उत्तर नेपालीमा, संक्षिप्त र स्पष्ट दिनुहोस्।
"""
    response = gemini_model.generate_content(prompt)
    return response.text.strip()

# -----------------------------
# Session Memory
# -----------------------------
if "memory" not in st.session_state:
    st.session_state.memory = []

# -----------------------------
# Display Chat History (chat bubbles)
# -----------------------------
for chat in st.session_state.memory:
    with st.chat_message("user"):
        st.markdown(chat['user'])
    with st.chat_message("assistant"):
        st.markdown(chat['assistant'])

# -----------------------------
# Chat Input
# -----------------------------
user_input = st.chat_input("❓ तपाईंको प्रश्न लेख्नुहोस् (Nepali):")

if user_input:
    retrieved_docs = retrieve_chunks(user_input)
    context = "\n".join(retrieved_docs) if retrieved_docs else "माफ गर्नुहोस्, जानकारी उपलब्ध छैन।"

    assistant_reply = generate_answer_gemini(context, user_input, st.session_state.memory)

    # Update memory (limit last 10 turns)
    st.session_state.memory.append({"user": user_input, "assistant": assistant_reply})
    st.session_state.memory = st.session_state.memory[-10:]

    # Display latest message immediately
    with st.chat_message("user"):
        st.markdown(user_input)
    with st.chat_message("assistant"):
        st.markdown(assistant_reply)
