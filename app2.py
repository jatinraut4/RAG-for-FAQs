import streamlit as st
import chromadb
import os
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# -----------------------------
# App Config
# -----------------------------
st.set_page_config(
    page_title="Nepali FAQ RAG Assistant",
    layout="centered"
)

st.title("🏥 Nepali Hospital FAQ Assistant")
st.write("LaBSE + ChromaDB + Gemini (RAG-based QA)")

# -----------------------------
# Configure Gemini API
# -----------------------------
genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")  # set your environment variable
)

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
    """Split text into chunks of ~chunk_size words with optional overlap"""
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
st.write(f"✅ Total chunks created: {len(chunks)}")

# -----------------------------
# Load LaBSE Embedding Model
# -----------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/LaBSE")

embedding_model = load_embedding_model()

# -----------------------------
# Initialize ChromaDB with chunked text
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
def retrieve_chunks(query, k=1):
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
def generate_answer_gemini(context, question):
    prompt = f"""
तपाईं अस्पतालको AI assistant हुनुहुन्छ।
तल दिइएको FAQ जानकारी प्रयोग गरेर मात्र उत्तर दिनुहोस्।
यदि उत्तर उपलब्ध छैन भने "माफ गर्नुहोस्, जानकारी उपलब्ध छैन।" भन्नुहोस्।

FAQ जानकारी:
{context}

प्रश्न:
{question}

उत्तर नेपालीमा, संक्षिप्त र स्पष्ट दिनुहोस्।
"""
    response = gemini_model.generate_content(prompt)
    return response.text.strip()

# -----------------------------
# Streamlit UI Input
# -----------------------------
user_query = st.text_input(
    "❓ तपाईंको प्रश्न लेख्नुहोस् (Nepali):",
    placeholder="appointment कसरी cancel गर्ने?"
)

# -----------------------------
# Main Logic
# -----------------------------
if user_query:
    retrieved_docs = retrieve_chunks(user_query)

    if not retrieved_docs:
        st.warning("माफ गर्नुहोस्, यो प्रश्नको जानकारी उपलब्ध छैन।")
    else:
        st.subheader("📌 Retrieved FAQ Chunks (RAG Context)")
        for doc in retrieved_docs:
            st.write("•", doc)

        # Build context from retrieved chunks
        context = "\n".join(retrieved_docs)

        # Generate answer using Gemini
        final_answer = generate_answer_gemini(context, user_query)

        st.subheader("✅ Final Answer (Gemini)")
        st.success(final_answer)
