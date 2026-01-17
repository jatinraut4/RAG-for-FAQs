import streamlit as st
import json
import chromadb
from sentence_transformers import SentenceTransformer

# -----------------------------
# App config
# -----------------------------
st.set_page_config(page_title="Nepali FAQ Assistant", layout="centered")

st.title("🏥 Nepali Hospital FAQ Assistant")
st.write("FAQ-based Question Answering using RAG")

# -----------------------------
# Load FAQ data
# -----------------------------
@st.cache_resource
def load_faq():
    with open("faq.json", "r", encoding="utf-8") as f:
        return json.load(f)

faqs = load_faq()

# -----------------------------
# Load embedding model
# -----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

model = load_model()

# -----------------------------
# Initialize ChromaDB
# -----------------------------
@st.cache_resource
def init_db(faqs):
    client = chromadb.Client()
    collection = client.create_collection(name="faq_collection")

    for i, faq in enumerate(faqs):
        text = f"प्रश्न: {faq['question']} उत्तर: {faq['answer']}"
        embedding = model.encode(text).tolist()

        collection.add(
            ids=[str(i)],
            documents=[text],
            embeddings=[embedding]
        )

    return collection

collection = init_db(faqs)

# -----------------------------
# Retrieval function
# -----------------------------
def retrieve_faq(query, k=3):
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    return results["documents"][0]

# -----------------------------
# UI Input
# -----------------------------
user_query = st.text_input(
    "❓ तपाईंको प्रश्न लेख्नुहोस् (Nepali):",
    placeholder="appointment कसरी cancel गर्ने?"
)

# -----------------------------
# On submit
# -----------------------------
if user_query:
    retrieved_docs = retrieve_faq(user_query)

    if not retrieved_docs:
        st.warning("माफ गर्नुहोस्, यो प्रश्नको जानकारी उपलब्ध छैन।")
    else:
        st.subheader("📌 Retrieved FAQ")
        for doc in retrieved_docs:
            st.write("•", doc)

        # Build RAG prompt
        context = "\n".join(retrieved_docs)

        prompt = f"""
तपाईं अस्पतालको voice assistant हुनुहुन्छ।
तल दिइएको जानकारी प्रयोग गरेर मात्र उत्तर दिनुहोस्।

FAQ जानकारी:
{context}

प्रश्न:
{user_query}

संक्षिप्त र स्पष्ट उत्तर नेपालीमा दिनुहोस्।
""".strip()

        st.subheader("🧠 RAG Prompt (LLM Input)")
        st.code(prompt, language="text")

        # Final answer (simple extraction)
        st.subheader("✅ Final Answer")
        st.success(retrieved_docs[0].split("उत्तर:")[-1].strip())
