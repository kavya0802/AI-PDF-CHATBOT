import streamlit as st
import os
import shutil
from dotenv import load_dotenv

# Import our custom modules
from database.db_manager import (
    register_user,
    login_user,
    add_pdf,
    get_user_pdfs,
    add_chat,
    get_chat_history,
    clear_chat_history
)
from utils.pdf_processor import extract_text_from_pdf, chunk_document
from embeddings.vector_store import VectorStore
from chatbot.rag_engine import RAGEngine

# Load environment variables
load_dotenv()

# Setup base directories
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Set page configurations
st.set_page_config(
    page_title="HACKER-CLASS AI PDF CHATBOT",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Cyberpunk & Glassmorphic CSS Styling
CYBER_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@300;400;700&display=swap');
    
    /* Base Reset & Fonts */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    code, pre, [class*="st-code"] {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Custom Theme Colors Override */
    .stApp {
        background: linear-gradient(135deg, #07090e 0%, #0d1117 100%);
        color: #e6edf3;
    }
    
    /* Glassmorphism Cards */
    div.stCard, .cyber-card {
        background: rgba(22, 27, 34, 0.4);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 255, 102, 0.15);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 20px;
    }
    
    /* Cyber Accents & Headers */
    .cyber-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00ff66 0%, #00d9ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 15px rgba(0, 255, 102, 0.2);
        letter-spacing: -0.5px;
        margin-bottom: 10px;
    }
    
    .cyber-subtitle {
        font-size: 1rem;
        color: #8b949e;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 25px;
        font-family: 'JetBrains Mono', monospace;
    }
    
    /* Pulse Telemetry Badge */
    .telemetry-badge {
        display: inline-flex;
        align-items: center;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        background: rgba(0, 255, 102, 0.1);
        color: #00ff66;
        border: 1px solid rgba(0, 255, 102, 0.3);
        box-shadow: 0 0 10px rgba(0, 255, 102, 0.1);
    }
    
    .telemetry-badge.offline {
        background: rgba(255, 69, 58, 0.1);
        color: #ff453a;
        border: 1px solid rgba(255, 69, 58, 0.3);
        box-shadow: 0 0 10px rgba(255, 69, 58, 0.1);
    }
    
    /* Metrics Layout */
    .metric-box {
        background: rgba(22, 27, 34, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-left: 4px solid #00d9ff;
        border-radius: 8px;
        padding: 15px;
        text-align: left;
    }
    .metric-box.active {
        border-left: 4px solid #00ff66;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #f0f6fc;
        line-height: 1;
        margin-bottom: 5px;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-family: 'JetBrains Mono', monospace;
    }
    
    /* Chat bubbles styling */
    .chat-bubble {
        padding: 15px 20px;
        border-radius: 12px;
        margin-bottom: 15px;
        line-height: 1.5;
        font-size: 0.95rem;
    }
    .chat-user {
        background: rgba(0, 217, 255, 0.08);
        border: 1px solid rgba(0, 217, 255, 0.2);
        color: #e6edf3;
        border-bottom-right-radius: 2px;
    }
    .chat-ai {
        background: rgba(22, 27, 34, 0.7);
        border: 1px solid rgba(0, 255, 102, 0.15);
        color: #e6edf3;
        border-bottom-left-radius: 2px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Hacker console frame style */
    .console-log {
        background: #05070a;
        border: 1px solid #1f242c;
        border-radius: 6px;
        padding: 10px 15px;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82rem;
        color: #00ff66;
        max-height: 200px;
        overflow-y: auto;
        margin-top: 10px;
    }
</style>
"""
st.markdown(CYBER_CSS, unsafe_allow_html=True)

# Initialize Session State
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "user" not in st.session_state:
    st.session_state.user = None
if "current_pdf_id" not in st.session_state:
    st.session_state.current_pdf_id = None
if "current_pdf_name" not in st.session_state:
    st.session_state.current_pdf_name = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"

# Helper: Clear Session Chats
def trigger_clear_chats():
    if st.session_state.authenticated and st.session_state.user:
        clear_chat_history(st.session_state.user["id"], st.session_state.current_pdf_id)
        st.session_state.chat_history = []
        st.toast("Chat history cleared!", icon="🧹")

# Helper: Handle active PDF selection
def select_active_pdf(pdf_id, pdf_name):
    st.session_state.current_pdf_id = pdf_id
    st.session_state.current_pdf_name = pdf_name
    # Reload chats scoped to this PDF
    if st.session_state.user:
        st.session_state.chat_history = get_chat_history(st.session_state.user["id"], pdf_id)
    st.toast(f"Switched context to: {pdf_name}", icon="📁")

# ==============================================================================
# AUTHENTICATION CONTAINER (LOGIN / SIGNUP)
# ==============================================================================
if not st.session_state.authenticated:
    st.markdown("<div style='height: 40px;'></div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.8, 1])
    
    with col2:
        st.markdown("<div class='cyber-title' style='text-align: center;'>🛡️ AEGIS CHATBOT</div>", unsafe_allow_html=True)
        st.markdown("<div class='cyber-subtitle' style='text-align: center;'>Securing Knowledge through Retrieval-Augmented Generation</div>", unsafe_allow_html=True)
        
        # Tabs for sleek login/signup toggles
        auth_tab1, auth_tab2 = st.tabs(["🔒 SECURE LOGIN", "🌐 REGISTER OPERATOR"])
        
        # Login Form
        with auth_tab1:
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            with st.form("login_form"):
                username = st.text_input("Operator Username")
                password = st.text_input("Clearance Code", type="password")
                submit_btn = st.form_submit_button("VALIDATE CLEARANCE", use_container_width=True)
                
                if submit_btn:
                    user, msg = login_user(username, password)
                    if user:
                        st.session_state.authenticated = True
                        st.session_state.user = user
                        # Load PDFs uploaded by user
                        user_pdfs = get_user_pdfs(user["id"])
                        if user_pdfs:
                            st.session_state.current_pdf_id = user_pdfs[0]["id"]
                            st.session_state.current_pdf_name = user_pdfs[0]["filename"]
                            st.session_state.chat_history = get_chat_history(user["id"], user_pdfs[0]["id"])
                        else:
                            st.session_state.current_pdf_id = None
                            st.session_state.current_pdf_name = "General Conversations"
                            st.session_state.chat_history = get_chat_history(user["id"], None)
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
                        
        # Signup Form
        with auth_tab2:
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            with st.form("signup_form"):
                reg_username = st.text_input("New Username (alphanumeric)")
                reg_password = st.text_input("New Password", type="password")
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submit = st.form_submit_button("REGISTER IN THE ROSTER", use_container_width=True)
                
                if reg_submit:
                    if reg_password != reg_confirm:
                        st.error("Passwords do not match!")
                    elif len(reg_password) < 6:
                        st.error("Clearance code must be at least 6 characters.")
                    else:
                        success, msg = register_user(reg_username, reg_password)
                        if success:
                            st.success(msg)
                            st.info("You can now switch to the SECURE LOGIN tab.")
                        else:
                            st.error(msg)

# ==============================================================================
# MAIN COMMAND CENTER DASHBOARD (AUTHENTICATED)
# ==============================================================================
else:
    # 1. Sidebar Configurations
    with st.sidebar:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size: 1.3rem; font-weight: 800; color: #00ff66; margin-bottom: 5px;'>🛡️ AEGIS COMMAND</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-family: \"JetBrains Mono\"; font-size: 0.8rem; color: #8b949e; margin-bottom: 25px;'>OPERATOR: {st.session_state.user['username'].upper()}</div>", unsafe_allow_html=True)
        
        # Section A: API Key Injector
        st.markdown("<div style='font-weight: 600; font-size: 0.9rem; color: #00d9ff; margin-bottom: 10px;'>📡 API SECURITY CLEARANCE</div>", unsafe_allow_html=True)
        
        api_provider = st.selectbox("LLM Provider", ["gemini", "openai"], index=0)
        
        # Load keys from environment defaults if available
        env_gemini_key = os.getenv("GEMINI_API_KEY", "")
        env_openai_key = os.getenv("OPENAI_API_KEY", "")
        
        if api_provider == "gemini":
            active_key = st.text_input("Gemini API Key", value=env_gemini_key, type="password", help="Leave blank to use environment default or run offline similarity simulation.")
        else:
            active_key = st.text_input("OpenAI API Key", value=env_openai_key, type="password", help="Leave blank to use environment default or run offline similarity simulation.")
            
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Section B: PDF Upload Portal
        st.markdown("<div style='font-weight: 600; font-size: 0.9rem; color: #00d9ff; margin-bottom: 10px;'>📥 FILE INGESTION DOCK</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Ingest target PDF", type=["pdf"], label_visibility="collapsed")
        
        if uploaded_file is not None:
            # Check if PDF already exists in database for this user to avoid duplications
            existing_pdfs = get_user_pdfs(st.session_state.user["id"])
            exists = any(p["filename"] == uploaded_file.name for p in existing_pdfs)
            
            if not exists:
                with st.spinner("Processing document index..."):
                    # 1. Save uploaded file physically
                    dest_path = os.path.join(UPLOAD_DIR, f"{st.session_state.user['id']}_{uploaded_file.name}")
                    with open(dest_path, "wb") as f:
                        shutil.copyfileobj(uploaded_file, f)
                        
                    # 2. Extract PDF text & chunk
                    extracted_pages = extract_text_from_pdf(dest_path)
                    
                    if not extracted_pages:
                        st.error("Incompatible file: The PDF does not contain extractable plain text. (Could be scanned image PDF without OCR)")
                    else:
                        # Chunk the documents
                        chunks = chunk_document(extracted_pages, chunk_size=800, chunk_overlap=150)
                        
                        # 3. Save PDF metadata to SQLite
                        file_size = os.path.getsize(dest_path)
                        pdf_id = add_pdf(
                            st.session_state.user["id"],
                            uploaded_file.name,
                            dest_path,
                            file_size
                        )
                        
                        # 4. Generate vector embeddings & Save index
                        store = VectorStore(pdf_id)
                        store.add_chunks(chunks, api_key=active_key, provider=api_provider)
                        
                        # Select newly uploaded PDF as active context
                        st.session_state.current_pdf_id = pdf_id
                        st.session_state.current_pdf_name = uploaded_file.name
                        st.session_state.chat_history = get_chat_history(st.session_state.user["id"], pdf_id)
                        st.toast(f"Ingested & Index Complete: {uploaded_file.name}", icon="✅")
                        st.rerun()
            else:
                st.warning("This PDF filename has already been ingested. See the active registries list below.")
                
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Section C: Active PDF Registry selection
        st.markdown("<div style='font-weight: 600; font-size: 0.9rem; color: #00d9ff; margin-bottom: 10px;'>📁 ACTIVE REGISTRIES</div>", unsafe_allow_html=True)
        user_pdfs = get_user_pdfs(st.session_state.user["id"])
        
        # General chat option
        general_selected = st.session_state.current_pdf_id is None
        gen_btn_style = "color: #00ff66; border: 1px solid rgba(0, 255, 102, 0.4);" if general_selected else "color: #8b949e;"
        
        if st.button("💬 General Knowledge Base", key="gen_ctx_btn", use_container_width=True):
            select_active_pdf(None, "General Conversations")
            st.rerun()
            
        # List of individual PDF ledgers
        for p in user_pdfs:
            is_active = st.session_state.current_pdf_id == p["id"]
            prefix = "🟢 " if is_active else "📄 "
            
            # Substrings long names
            disp_name = p["filename"]
            if len(disp_name) > 24:
                disp_name = disp_name[:21] + "..."
                
            if st.button(f"{prefix}{disp_name}", key=f"pdf_btn_{p['id']}", use_container_width=True):
                select_active_pdf(p["id"], p["filename"])
                st.rerun()
                
        # Spacer
        st.markdown("<div style='height: 40px;'></div>", unsafe_allow_html=True)
        
        # Clear Chats & Logout Actions
        col_act1, col_act2 = st.columns(2)
        with col_act1:
            if st.button("🧹 Clear Chat", use_container_width=True):
                trigger_clear_chats()
                st.rerun()
        with col_act2:
            if st.button("🚪 Logout", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.user = None
                st.session_state.current_pdf_id = None
                st.toast("Cleared access session. Offline.", icon="🔒")
                st.rerun()

    # 2. Main Dashboard Panel
    # Title Header Block
    st.markdown("<div class='cyber-title'>🛡️ AEGIS DIGITAL COMMAND CENTER</div>", unsafe_allow_html=True)
    
    # Telemetry Status Widget
    has_active_key = active_key and active_key.strip()
    status_label = f"SECURED CONTEXT: {st.session_state.current_pdf_name.upper()}"
    
    col_t1, col_t2 = st.columns([3.5, 1])
    with col_t1:
        st.markdown(f"<div style='font-family: \"JetBrains Mono\"; font-size: 0.9rem; color: #8b949e; letter-spacing: 0.5px;'>{status_label}</div>", unsafe_allow_html=True)
    with col_t2:
        if has_active_key:
            st.markdown(f"<div class='telemetry-badge' style='float: right;'>● {api_provider.upper()} API ONLINE</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='telemetry-badge offline' style='float: right;'>● SIMULATION MODE (OFFLINE)</div>", unsafe_allow_html=True)
            
    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
    
    # Metrics Row
    c_m1, c_m2, c_m3 = st.columns(3)
    
    total_pdfs_count = len(user_pdfs)
    active_pdf_chats = get_chat_history(st.session_state.user["id"], st.session_state.current_pdf_id)
    chat_queries_count = len(active_pdf_chats)
    
    # Calculate total size
    total_bytes = sum(p["file_size"] for p in user_pdfs)
    total_size_mb = total_bytes / (1024 * 1024)
    
    with c_m1:
        st.markdown(f"""
        <div class='metric-box'>
            <div class='metric-value'>{total_pdfs_count}</div>
            <div class='metric-label'>Ingested Documents</div>
        </div>
        """, unsafe_allow_html=True)
    with c_m2:
        st.markdown(f"""
        <div class='metric-box active'>
            <div class='metric-value'>{chat_queries_count}</div>
            <div class='metric-label'>Scoped QA Queries Logged</div>
        </div>
        """, unsafe_allow_html=True)
    with c_m3:
        st.markdown(f"""
        <div class='metric-box'>
            <div class='metric-value'>{total_size_mb:.2f} MB</div>
            <div class='metric-label'>Indexed Memory Footprint</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # 3. Main Chat Interface Area
    st.markdown("<div style='font-weight: 600; font-size: 1.1rem; color: #00ff66; margin-bottom: 15px;'>🛰️ SECURE COMMUNICATION CHANNELS</div>", unsafe_allow_html=True)
    
    chat_container = st.container()
    
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown(f"""
            <div class='cyber-card' style='text-align: center; padding: 40px;'>
                <div style='font-size: 2.5rem; margin-bottom: 15px;'>💬</div>
                <div style='font-size: 1.1rem; font-weight: 600; color: #00d9ff;'>Secure Chain-of-Thought Interface Active</div>
                <div style='font-size: 0.85rem; color: #8b949e; margin-top: 5px; font-family: \"JetBrains Mono\";'>
                    No logs recorded in this ledger. Type a prompt below to initiate retrieval operations.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for idx, message in enumerate(st.session_state.chat_history):
                # User prompt bubble
                st.markdown(f"""
                <div class='chat-bubble chat-user'>
                    <span style='font-family: \"JetBrains Mono\"; font-weight: 700; color: #00d9ff; font-size: 0.8rem;'>USER // OPERATOR:</span><br/>
                    {message['question']}
                </div>
                """, unsafe_allow_html=True)
                
                # AI response bubble
                st.markdown(f"""
                <div class='chat-bubble chat-ai'>
                    <span style='font-family: \"JetBrains Mono\"; font-weight: 700; color: #00ff66; font-size: 0.8rem;'>AEGIS // COGNITIVE_UNIT:</span><br/>
                    {message['answer']}
                </div>
                """, unsafe_allow_html=True)
                
    # 4. Input Prompt Form
    with st.form("chat_input_form", clear_on_submit=True):
        prompt_text = st.text_input("Enter secure prompt inquiry...", placeholder="Ask a question about the active PDF registry...")
        col_btn1, col_btn2 = st.columns([4, 1])
        with col_btn2:
            submit_prompt = st.form_submit_button("TRANSMIT INQUIRY ⚡", use_container_width=True)
            
        if submit_prompt and prompt_text.strip():
            user_input = prompt_text.strip()
            
            with st.spinner("Executing Semantic Search & Retrieval Pipeline..."):
                if st.session_state.current_pdf_id is None:
                    # General Chat (PDF-Free)
                    answer = "Aegis general cognitive subsystem is operational. Ask me anything, or upload a PDF document on the sidebar to trigger specialized Retrieval-Augmented Generation context!"
                    retrieved_chunks = []
                else:
                    # RAG Retrieval & Prompt Synthesizer
                    answer, retrieved_chunks = RAGEngine.query(
                        query=user_input,
                        pdf_id=st.session_state.current_pdf_id,
                        api_key=active_key,
                        provider=api_provider,
                        top_k=4
                    )
                    
                # Save QA record in SQLite Database
                add_chat(
                    st.session_state.user["id"],
                    st.session_state.current_pdf_id,
                    user_input,
                    answer
                )
                
                # Append to active Session State chat list
                st.session_state.chat_history.append({
                    "question": user_input,
                    "answer": answer
                })
                
                # Trigger screen refresh to show new bubble immediately
                st.rerun()

    # 5. Live Retrieval Citation Telemetry Console (Collapsible)
    # Shown only when we have chats in progress and an active PDF selected
    if st.session_state.chat_history and st.session_state.current_pdf_id is not None:
        st.markdown("<div style='height: 25px;'></div>", unsafe_allow_html=True)
        with st.expander("🔍 INTERACTIVE REAL-TIME VECTOR CONTEXT CONSOLE", expanded=False):
            st.markdown(f"<div style='font-family: \"JetBrains Mono\"; font-size: 0.82rem; color: #8b949e; margin-bottom: 10px;'>ACTIVE INDEX ID: index_{st.session_state.current_pdf_id}.json</div>", unsafe_allow_html=True)
            
            # Fetch and reload the vector store index to show citations of the last query
            store = VectorStore(st.session_state.current_pdf_id)
            if store.load() and st.session_state.chat_history:
                last_chat = st.session_state.chat_history[-1]
                last_question = last_chat["question"]
                
                last_chunks = store.search(last_question, top_k=4, api_key=active_key, provider=api_provider)
                
                if last_chunks:
                    st.markdown("<div style='font-size: 0.85rem; color: #00ff66; font-family: \"JetBrains Mono\";'>RETRIEVED VECTOR CHUNKS:</div>", unsafe_allow_html=True)
                    console_content = ""
                    for i, c in enumerate(last_chunks):
                        console_content += f"[{i+1}] MATCH SCORE: {c.get('score', 0.0):.4f} | PAGE SOURCE: Page {c['page']}\n"
                        console_content += f"    RAW SEGMENT: \"{c['text'][:120]}...\"\n"
                        console_content += f"    --------------------------------------------------------------------------------\n"
                    st.markdown(f"<pre class='console-log'>{console_content}</pre>", unsafe_allow_html=True)
                else:
                    st.info("Ingest documents first to populate the real-time vector logs.")
            else:
                st.info("Ingest documents first to populate the real-time vector logs.")
