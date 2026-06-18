import os
import streamlit as st
import tempfile
from dotenv import load_dotenv

# Load workspace modules
from document_processor import ingest_complex_document, collection
from agent_rag import app as rag_app

# Page Configurations
st.set_page_config(
    page_title="OmniCRAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Main Background & Gradient Headers */
    .main {
        background-color: #0f111a;
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Title Stylings */
    h1 {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        font-size: 2.8rem !important;
        letter-spacing: -0.05rem;
    }
    
    /* Metric Card styling */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    
    .metric-header {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #6366f1;
    }

    /* Steps Log Container */
    .step-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-right: 10px;
        margin-bottom: 6px;
    }
    .badge-local { background-color: #1e3a8a; color: #3b82f6; border: 1px solid #3b82f6; }
    .badge-web { background-color: #701a75; color: #d946ef; border: 1px solid #d946ef; }
    .badge-rewrite { background-color: #7c2d12; color: #f97316; border: 1px solid #f97316; }
    .badge-generate { background-color: #064e3b; color: #10b981; border: 1px solid #10b981; }

    /* Custom chat bubbles */
    .assistant-bubble {
        background: #1e293b;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 16px 20px;
        margin: 10px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# SIDEBAR: DOCUMENT INGESTION
# -------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=80)
    st.markdown("## Workspace Controller")
    st.markdown("Upload documents containing complex tables, visual layouts, and structures.")
    
    uploaded_file = st.file_uploader(
        "Upload Document", 
        type=["pdf", "docx", "csv", "xlsx", "xls", "txt", "md"],
        help="Supports layout-aware PDF parsing, Microsoft Word tables, Excel sheets, CSVs, and markdown text."
    )
    
    if uploaded_file is not None:
        if st.button("🚀 Process & Ingest Document", use_container_width=True):
            with st.spinner("Analyzing document structure & tables..."):
                # Save file to a temporary location to process it
                suffix = os.path.splitext(uploaded_file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_file_path = temp_file.name
                
                try:
                    # Run complex document ingestion pipeline
                    ingest_complex_document(temp_file_path)
                    st.toast("⚡ Document successfully indexed!", icon="✅")
                    
                    # Clean up temp file, ignoring Windows permission locks
                    try:
                        os.unlink(temp_file_path)
                    except Exception:
                        pass
                        
                    st.rerun()
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
                    
    st.divider()
    
    # Vector store inspection panel
    st.markdown("### 📊 Vector Index Metrics")
    try:
        total_chunks = len(collection.get()["ids"])
    except Exception:
        total_chunks = 0
        
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-header">Active Database Chunks</div>
        <div class="metric-val">{total_chunks}</div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🗑️ Clear Vector Index", type="secondary", use_container_width=True):
        try:
            # Delete all documents by IDs to reset it without breaking the reference instance
            db_docs = collection.get()
            if db_docs and "ids" in db_docs and db_docs["ids"]:
                collection.delete(ids=db_docs["ids"])
            st.toast("Collection index cleared!", icon="🧹")
            st.rerun()
        except Exception as e:
            st.error(f"Error resetting database: {e}")

# -------------------------------------------------------------
# MAIN APP BODY: CONVERSATION COPILOT
# -------------------------------------------------------------
st.title("🧠 OmniCRAG")
st.markdown("A robust LangGraph CRAG assistant featuring anti-hallucination checks and live web search fallbacks.")

# Initialize chat session history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Prompt Input
if prompt := st.chat_input("Ask a question about the uploaded document..."):
    # Display user's question
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Invoke LangGraph RAG Agent
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        status_placeholder = st.empty()
        
        # Initial Graph Input State
        graph_inputs = {
            "query": prompt,
            "current_search_query": prompt,
            "retrieved_docs": [],
            "draft_answer": "",
            "retry_count": 0,
            "source_origin": "local"
        }
        
        # Log nodes run for interactive feedback
        status_placeholder.markdown("*Initializing corrective retrieval flow...*")
        
        try:
            # Execute LangGraph steps and update the UI
            outputs = rag_app.invoke(graph_inputs)
            
            # Show response in the UI
            response_placeholder.markdown(outputs["draft_answer"])
            
            # Display run summaries/metadata
            origin = outputs.get("source_origin", "local")
            badge_class = "badge-local" if origin == "local" else "badge-web"
            origin_name = "Local Document Collection" if origin == "local" else "Tavily Web Index"
            
            status_placeholder.markdown(f"""
            <div style="margin-top: 15px;">
                <span class="step-badge {badge_class}">Source: {origin_name}</span>
                <span class="step-badge badge-generate">Retries: {outputs.get('retry_count', 0)}</span>
            </div>
            """, unsafe_allow_html=True)
            
            # Save assistant response to memory
            st.session_state.messages.append({
                "role": "assistant", 
                "content": outputs["draft_answer"]
            })
            
        except Exception as e:
            status_placeholder.empty()
            response_placeholder.error(f"Agent Execution Error: {e}")
            st.info("💡 Ensure your `.env` contains valid GROQ_API_KEY and TAVILY_API_KEY variables.")
