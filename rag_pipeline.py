import os
from typing import List, Dict
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter # type: ignore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA # type: ignore
from langchain.prompts import PromptTemplate # type: ignore

class SwiggyRAGPipeline:
    def __init__(self, pdf_path: str):
        """
        Initialize the RAG pipeline for Swiggy Annual Report
        
        Args:
            pdf_path: Path to the Swiggy Annual Report PDF
        """
        self.pdf_path = pdf_path
        self.vector_store = None
        self.retriever = None
        self.qa_chain = None

        # FAISS local index path
        self.index_path = "faiss_index"

        # Store embeddings model in self
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize components
        self._load_and_process_document()
        self._setup_llm()
        self._create_qa_chain()
    
    
    def _load_and_process_document(self):
        """Load PDF and create vector store"""

        # If FAISS index exists locally, load it and skip PDF processing
        if os.path.exists(self.index_path):
            print("Loading FAISS index from local storage...")

            self.vector_store = FAISS.load_local(
                self.index_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )

            # Create retriever
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )
            return

        # Otherwise build FAISS from scratch
        print("Loading PDF...")
        text = self._extract_text_from_pdf()
        
        print("Splitting text into chunks...")
        chunks = self._split_text(text)
        
        print("Creating embeddings and vector store...")
        self._create_vector_store(chunks)
    
    
    def _extract_text_from_pdf(self) -> str:
        """Extract text from PDF file"""
        reader = PdfReader(self.pdf_path)
        text = ""
        
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            text += f"\n\n--- Page {page_num + 1} ---\n\n{page_text}"
        
        return text
    
    
    def _split_text(self, text: str) -> List[str]:
        """Split text into chunks for better retrieval"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        
        chunks = text_splitter.split_text(text)
        print(f"   Created {len(chunks)} chunks")
        
        return chunks
    
    
    def _create_vector_store(self, chunks: List[str]):
        """Create FAISS vector store from text chunks"""

        # Use self.embeddings instead of creating new local embeddings
        self.vector_store = FAISS.from_texts(chunks, self.embeddings)

        # Save FAISS index locally after creating it 
        self.vector_store.save_local(self.index_path)
        print("FAISS index saved locally!")
        
        # Create retriever
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
    
    
    def _setup_llm(self):
        """Setup Ollama LLM"""
        print("Setting up Mistral LLM...")
        self.llm = Ollama(model="mistral")
    
    
    def _create_qa_chain(self):
        """Create the QA chain with custom prompt"""
        template = """You are a helpful assistant analyzing the Swiggy Annual Report FY 2023-24.
        Use ONLY the following context to answer the question. If you cannot find the answer in the context, say "I cannot find this information in the Swiggy Annual Report."
        DO NOT make up information or use external knowledge. Be precise and factual.

Context:
{context}

Question: {question}

Answer: Let me provide the information based on the report:"""
        
        PROMPT = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
    
    
    def query(self, question: str) -> Dict:
        """Query the RAG system with a question"""
        print(f"\n Question: {question}")
        print("Searching relevant context...")
        
        result = self.qa_chain({"query": question})
        
        return {
            "answer": result["result"],
            "source_documents": result["source_documents"]
        }
    
    
    def get_sources(self, source_docs) -> List[str]:
        """Format source documents for display"""
        sources = []
        
        for i, doc in enumerate(source_docs, 1):
            sources.append(f"Source {i}:\n{doc.page_content[:300]}...")
        
        return sources


# Test the pipeline
if __name__ == "__main__":
    pdf_path = "data/swiggy_annual_report_2023_24.pdf"
    
    print("Initializing RAG Pipeline...\n")
    rag = SwiggyRAGPipeline(pdf_path)
    
    # Test query
    question = "What was Swiggy's total revenue in FY 2023-24?"
    result = rag.query(question)
    
    print("\n Answer:")
    print(result["answer"])
    
    print("\n Supporting Context:")
    sources = rag.get_sources(result["source_documents"])
    for source in sources:
        print(f"\n{source}")
