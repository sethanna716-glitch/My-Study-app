import streamlit as st
import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredPowerPointLoader,
    UnstructuredWordDocumentLoader,
    TextLoader
)
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Page configuration
st.set_page_config(
    page_title="AI Quiz Generator",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem;
        font-size: 1.1rem;
        border-radius: 8px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .quiz-container {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

def load_document(file_path):
    """Load document based on file extension"""
    ext = Path(file_path).suffix.lower()
    
    if ext == '.pdf':
        loader = PyPDFLoader(file_path)
    elif ext in ['.ppt', '.pptx']:
        loader = UnstructuredPowerPointLoader(file_path)
    elif ext in ['.doc', '.docx']:
        loader = UnstructuredWordDocumentLoader(file_path)
    elif ext == '.txt':
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")
    
    return loader.load()

@st.cache_resource
def get_embeddings():
    """Cache embeddings model"""
    return HuggingFaceEmbeddings()

def generate_quiz(file_path, num_questions, question_type):
    """Generate quiz questions from document"""
    try:
        # Load document
        with st.spinner("📄 Loading document..."):
            docs = load_document(file_path)
            st.success(f"✅ Loaded {len(docs)} page(s)")
        
        # Create embeddings
        with st.spinner("🧠 Creating embeddings..."):
            embeddings = get_embeddings()
            vectorstore = FAISS.from_documents(docs, embeddings)
            st.success("✅ Embeddings created")
        
        # Initialize LLM
        with st.spinner("🤖 Initializing AI model..."):
            llm = OllamaLLM(model="llama3")
            st.success("✅ AI model ready")
        
        # Query documents
        query = f"Create {num_questions} quiz questions from the document"
        relevant_docs = vectorstore.similarity_search(query, k=min(4, len(docs)))
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Create prompt based on question type
        if question_type == "Multiple Choice":
            prompt = f"""Based on the following context, create exactly {num_questions} multiple choice quiz questions:

Context:
{context}

Please create {num_questions} quiz questions. Format each question as:

Question [number]:
[Question text]

A) [Option A]
B) [Option B]
C) [Option C]
D) [Option D]

Correct Answer: [Letter]
Explanation: [Brief explanation]

---"""
        else:  # True/False
            prompt = f"""Based on the following context, create exactly {num_questions} true/false quiz questions:

Context:
{context}

Please create {num_questions} true/false questions. Format each question as:

Question [number]:
[Statement]

Answer: [True/False]
Explanation: [Brief explanation]

---"""
        
        # Generate questions
        with st.spinner(f"✨ Generating {num_questions} quiz questions..."):
            response = llm.invoke(prompt)
        
        return response, None
    
    except Exception as e:
        if "Connection refused" in str(e):
            error_msg = """
            ❌ **Cannot connect to Ollama!**
            
            Please make sure:
            1. Ollama is installed from https://ollama.ai
            2. Ollama service is running
            3. llama3 model is downloaded: `ollama pull llama3`
            """
            return None, error_msg
        else:
            return None, f"❌ Error: {str(e)}"

def main():
    # Header
    st.title("📝 AI Quiz Generator")
    st.markdown("Generate quiz questions from any document using AI")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload Document",
            type=['pdf', 'ppt', 'pptx', 'doc', 'docx', 'txt'],
            help="Supported formats: PDF, PPT, DOCX, TXT"
        )
        
        st.divider()
        
        # Number of questions
        num_questions = st.slider(
            "Number of Questions",
            min_value=1,
            max_value=20,
            value=5,
            help="Select how many questions to generate"
        )
        
        # Question type
        question_type = st.selectbox(
            "Question Type",
            ["Multiple Choice", "True/False"],
            help="Choose the type of questions"
        )
        
        st.divider()
        
        # Generate button
        generate_btn = st.button("🚀 Generate Quiz", use_container_width=True)
        
        st.divider()
        
        # Info
        with st.expander("ℹ️ About"):
            st.markdown("""
            **AI Quiz Generator** uses advanced AI to create quiz questions from your documents.
            
            **Supported Formats:**
            - PDF (.pdf)
            - PowerPoint (.ppt, .pptx)
            - Word (.doc, .docx)
            - Text (.txt)
            
            **Requirements:**
            - Ollama installed and running
            - llama3 model downloaded
            """)
    
    # Main content
    if not uploaded_file:
        # Welcome screen
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("""
            <div style='text-align: center; padding: 3rem;'>
                <h2>👋 Welcome!</h2>
                <p style='font-size: 1.2rem; color: #666;'>
                    Upload a document to get started
                </p>
                <p style='color: #999;'>
                    Supported formats: PDF, PPT, DOCX, TXT
                </p>
            </div>
            """, unsafe_allow_html=True)
    else:
        # Display file info
        st.info(f"📄 **File:** {uploaded_file.name} ({uploaded_file.size / 1024:.2f} KB)")
        
        if generate_btn:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            try:
                # Generate quiz
                result, error = generate_quiz(tmp_file_path, num_questions, question_type)
                
                if error:
                    st.error(error)
                else:
                    st.success("✅ Quiz generated successfully!")
                    
                    # Display quiz
                    st.markdown("---")
                    st.markdown(f"### 📋 Your {question_type} Quiz ({num_questions} Questions)")
                    
                    st.markdown(f"""
                    <div class='quiz-container'>
                    {result.replace(chr(10), '<br>')}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Download button
                    st.download_button(
                        label="📥 Download Quiz",
                        data=result,
                        file_name=f"quiz_{Path(uploaded_file.name).stem}.txt",
                        mime="text/plain"
                    )
            
            finally:
                # Clean up temp file
                if os.path.exists(tmp_file_path):
                    os.unlink(tmp_file_path)
        
        elif 'last_result' in st.session_state:
            # Show previous result
            st.markdown("---")
            st.markdown(f"### 📋 Generated Quiz")
            st.markdown(st.session_state.last_result)

if __name__ == "__main__":
    main()
