# app.py

import streamlit as st
from rag_pipeline import SwiggyRAGPipeline
import time

# Page configuration
st.set_page_config(
    page_title="Swiggy Annual Report Q&A",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #FC8019;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .answer-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #FC8019;
        margin: 20px 0;
        color: #1f1f1f;
        font-size: 1rem;
        line-height: 1.6;
    }
    .source-box {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        margin: 10px 0;
        color: #1f1f1f;
        font-size: 0.9rem;
    }
    .stButton>button {
        background-color: #FC8019;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 10px 25px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #e67312;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Header
st.markdown('<div class="main-header">Swiggy Annual Report Q&A System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask questions about Swiggy\'s FY 2023-24 Annual Report</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This RAG-based Q&A system allows you to ask questions about 
    **Swiggy's Annual Report for FY 2023-24**.
    
    ### How it works:
    1. Enter your question in the text box
    2. Click 'Get Answer'
    3. View the answer with supporting context
    
    ### Technology Stack:
    - **LLM**: Mistral (via Ollama)
    - **Embeddings**: HuggingFace Sentence Transformers
    - **Vector DB**: FAISS
    - **Framework**: LangChain
    - **UI**: Streamlit
    """)
    
    st.divider()
    
    st.header("Document Info")
    st.markdown("""
    **Document**: Swiggy Annual Report FY 2023-24  
    **Source**: [Swiggy Official Website](https://www.swiggy.com/corporate/wp-content/uploads/2024/10/Annual-Report-FY-2023-24-1.pdf)
    """)
    
    st.divider()
    
    if st.button("Reset Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Ask Your Question")
    
    # Initialize RAG pipeline
    if st.session_state.rag_pipeline is None:
        with st.spinner("Initializing RAG Pipeline... (This may take a minute on first run)"):
            try:
                pdf_path = "data/swiggy_annual_report_2023_24.pdf"
                st.session_state.rag_pipeline = SwiggyRAGPipeline(pdf_path)
                st.success("System ready!")
            except Exception as e:
                st.error(f"Error initializing system: {str(e)}")
                st.stop()
    
    # Question input
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What was Swiggy's total revenue in FY 2023-24?",
        key="question_input"
    )
    
    # Sample questions
    with st.expander("Sample Questions"):
        sample_questions = [
            "What was Swiggy's total revenue in FY 2023-24?",
            "What is Swiggy's mission?",
            "How many cities does Swiggy operate in?",
            "What are the main business segments of Swiggy?",
            "Who is the CEO of Swiggy?",
            "What was the net loss in FY 2023-24?",
            "How many restaurant partners does Swiggy have?",
            "What is Instamart?",
            "When was Dineout acquired?",
            "What are the subsidiaries of Swiggy?"
        ]
        for sq in sample_questions:
            if st.button(sq, key=sq):
                question = sq
                st.session_state.question_input = sq
    
    # Get answer button
    if st.button("Get Answer", type="primary"):
        if question:
            with st.spinner("Thinking..."):
                try:
                    # Get answer from RAG pipeline
                    result = st.session_state.rag_pipeline.query(question)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": result["answer"],
                        "sources": result["source_documents"]
                    })
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please enter a question!")
    
    # Display chat history
    if st.session_state.chat_history:
        st.divider()
        st.header("Conversation History")
        
        for idx, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.container():
                st.markdown(f"### Question {len(st.session_state.chat_history) - idx}")
                st.info(chat["question"])
                
                st.markdown("### Answer")
                st.markdown(f'<div class="answer-box">{chat["answer"]}</div>', unsafe_allow_html=True)
                
                # Show sources in expander
                with st.expander(" View Supporting Context"):
                    for i, doc in enumerate(chat["sources"], 1):
                        st.markdown(f'<div class="source-box"><strong>Source {i}:</strong><br>{doc.page_content[:400]}...</div>', 
                                  unsafe_allow_html=True)
                
                st.divider()

with col2:
    st.header("Statistics")
    
    if st.session_state.rag_pipeline:
        st.metric("Total Questions Asked", len(st.session_state.chat_history))
        st.metric("System Status", "Active")
        st.metric("Model", "Mistral")
    
    st.divider()
    
    st.header("Settings")
    
    # Add some interactive settings
    show_sources = st.checkbox("Show source context", value=True)

    
    st.divider()
    
    st.header("Tips")
    st.markdown("""
    - **Be specific** in your questions
    - Ask about **financial data**, **operations**, or **business strategy**
    - The system only answers from the report content
    - Responses are based **strictly on the document**
    """)

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>Built using LangChain, Ollama (Mistral), FAISS & Streamlit</p>
    <p>Data Source: <a href='https://www.swiggy.com/corporate/wp-content/uploads/2024/10/Annual-Report-FY-2023-24-1.pdf' target='_blank'>Swiggy Annual Report FY 2023-24</a></p>
</div>
""", unsafe_allow_html=True)