import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Library AI Search",
    page_icon="🧠",
    layout="wide" # Uses more screen space for the table
)

# --- SIDEBAR: SETTINGS & UPLOAD ---
with st.sidebar:
    st.title("⚙️ Library Manager")
    st.write("Upload your book list here.")
    
    # THE FILE UPLOADER
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    st.info("ℹ️ Your CSV must have two columns: 'Title' and 'Summary'.")
    st.divider()
    st.write("Model: all-mpnet-base-v2 (High Accuracy)")

# --- MAIN APP TITLE ---
st.title("🧠 AI Library Search")
st.caption("Upload a CSV file in the sidebar to search your own books.")

# --- STEP 1: LOAD THE BRAIN (Cached) ---
@st.cache_resource
def load_model():
    return SentenceTransformer('all-mpnet-base-v2')

with st.spinner("Waking up the AI Brain..."):
    model = load_model()

# --- STEP 2: LOAD DATA (Demo vs. Uploaded) ---
@st.cache_data
def load_data(file):
    # If USER uploaded a file, use it
    if file is not None:
        try:
            df = pd.read_csv(file)
            # Check if columns exist
            if 'Title' not in df.columns or 'Summary' not in df.columns:
                st.error("❌ CSV Error: Your file must have columns named 'Title' and 'Summary'.")
                return None
            return df
        except Exception as e:
            st.error(f"Error reading file: {e}")
            return None
    
    # ELSE: Use Default Demo Data
    else:
        data = [
            {'Title': 'The Martian', 'Summary': 'An astronaut is stranded on Mars and uses science and botany to survive against all odds.'},
            {'Title': 'Dune', 'Summary': 'A sci-fi epic set on a desert planet involving politics, religion, and spice.'},
            {'Title': 'Thinking, Fast and Slow', 'Summary': 'A book about how our brains work, covering the two systems of thought: fast, intuitive, and slow, rational.'},
            {'Title': 'Clean Code', 'Summary': 'A handbook of agile software craftsmanship. It teaches you how to write code that is easy to read and maintain.'}
        ]
        return pd.DataFrame(data)

# Run the loader
df = load_data(uploaded_file)

# If data loaded successfully, proceed
if df is not None:
    
    st.write(f"📚 **Searching through {len(df)} books...**")

    # --- STEP 3: VECTORIZE (The Learning Phase) ---
    # We cache this so we don't re-learn the same CSV twice
    @st.cache_data
    def vectorize_books(_model, texts):
        return _model.encode(texts, convert_to_tensor=True)

    with st.spinner("Reading and indexing books..."):
        # This runs instantly for small files, takes a few seconds for large ones
        book_vectors = vectorize_books(model, df['Summary'].astype(str).tolist())

    # --- STEP 4: SEARCH INTERFACE ---
    query = st.text_input("Describe what you want to read:", placeholder="e.g., A story about survival in a harsh environment")

    if query:
        # Search Logic
        query_vec = model.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(query_vec, book_vectors)[0]
        
        # Get Top 3
        top_k = min(3, len(df))
        top_results = torch.topk(scores, k=top_k)
        
        st.markdown("### 🔍 Recommended for you:")
        
        for score, idx in zip(top_results.values, top_results.indices):
            confidence = score.item()
            
            # Show result if confidence is decent (> 25%)
            if confidence > 0.25:
                row = df.iloc[int(idx)]
                
                # Visual Card for each book
                with st.container():
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        # Display a generic book icon (or cover image if you had one)
                        st.markdown("# 📖")
                    with col2:
                        st.markdown(f"**{row['Title']}**")
                        st.write(row['Summary'])
                        st.caption(f"Match Confidence: {int(confidence*100)}%")
                    st.divider()
            else:
                # If the best match is too weak
                st.warning("No good matches found. Try describing it differently!")
                break