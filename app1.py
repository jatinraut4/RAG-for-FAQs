import streamlit as st
import json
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
    api_key=os.getenv("GEMINI_API_KEY")  # set env variable
)

# -----------------------------
# Load FAQ Data
# -----------------------------
@st.cache_resource
def load_faq():
    with open("faq2.json", "r", encoding="utf-8") as f:
        return json.load(f)

faqs = load_faq()

# -----------------------------
# Load LaBSE Embedding Model
# -----------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/LaBSE")

embedding_model = load_embedding_model()

# -----------------------------
# Initialize ChromaDB
# -----------------------------
@st.cache_resource
def init_chroma(faqs):
    client = chromadb.Client()
    collection = client.create_collection(name="faq_collection")

    for i, faq in enumerate(faqs):
        text = f"प्रश्न: {faq['question']} उत्तर: {faq['answer']}"
        embedding = embedding_model.encode(text).tolist()

        collection.add(
            ids=[str(i)],
            documents=[text],
            embeddings=[embedding]
        )

    return collection

collection = init_chroma(faqs)

# -----------------------------
# Retrieval Function
# -----------------------------
def retrieve_faq(query, k=3):
    query_embedding = embedding_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    return results["documents"][0]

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
# UI Input
# -----------------------------
user_query = st.text_input(
    "❓ तपाईंको प्रश्न लेख्नुहोस् (Nepali):",
    placeholder="appointment कसरी cancel गर्ने?"
)

# -----------------------------
# Main Logic
# -----------------------------
if user_query:
    retrieved_docs = retrieve_faq(user_query)

    if not retrieved_docs:
        st.warning("माफ गर्नुहोस्, यो प्रश्नको जानकारी उपलब्ध छैन।")
    else:
        st.subheader("📌 Retrieved FAQ (RAG Context)")
        for doc in retrieved_docs:
            st.write("•", doc)

        # Build context
        context = "\n".join(retrieved_docs)

        # Generate answer using Gemini
        final_answer = generate_answer_gemini(context, user_query)

        st.subheader("✅ Final Answer (Gemini)")
        st.success(final_answer)
