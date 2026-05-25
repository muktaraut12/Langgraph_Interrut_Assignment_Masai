import os
from typing import TypedDict, List
from dotenv import load_dotenv

# 1. GRAPH MANAGEMENT
# StateGraph coordinates our nodes and edges dynamically.
from langgraph.graph import StateGraph, END

# 2. MODEL INTEGRATIONS
# ChatOpenAI interfaces with the LLM; OpenAIEmbeddings vectorizes our text data.
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 3. SCHEMAS & UTILITIES
# Document acts as a structural wrapper for text chunking and vector storage.
from langchain_core.documents import Document

# 4. TEXT SPLITTING
# RecursiveCharacterTextSplitter splits massive context data into manageable parts.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 5. VECTOR DATABASE
# FAISS handles in-memory semantic similarity search operations.
from langchain_community.vectorstores import FAISS

# Load environments variables securely from .env file
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# ==========================================
# INITIALIZE MODELS AND DATABASES
# ==========================================

# Initializing Chat model and Embeddings configuration
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) # Updated to a modern cost-efficient default
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Define AgentState schema mapping structure
class AgentState(TypedDict):
    question: str
    documents: List[Document]
    ans: str
    needs_retrieval: bool

# Raw reference dataset sentences regarding core AI systems
sample_texts = [
    "LangGraph is a framework designed to build stateful, multi-actor applications with graph-based orchestration.",
    "LangChain provides a modular suite of tools and abstractions to easily connect language models with external data sources.",
    "Retrieval-Augmented Generation (RAG) improves LLM responses by fetching relevant factual context from an external knowledge base.",
    "Agentic RAG elevates standard retrieval by using autonomous LLM agents to evaluate, search, and iteratively refine the source context."
]

# Standardize text elements into LangChain Document instances
documents = [Document(page_content=text) for text in sample_texts]

# Build your searchable Vector database using FAISS in-memory mechanics
vectorstore = FAISS.from_documents(documents, embeddings)

# Convert the vector database into a functional search retriever instance
# search_kwargs={"k": 3} restricts retrieval to the top 3 closest items
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# ==========================================
# LANGGRAPH STATE GRAPH NODES
# ==========================================

def decide_retrieval(state: AgentState) -> dict:
    """Evaluates user query to determine if vector search context is necessary."""
    question = state["question"]
    retrieval_keywords = ["what", "who", "when", "where", "why", "how", "explain", "define"]
    
    # Flags true if any explicit retrieval question modifier is located
    needs_retrieval = any(keyword in question.lower() for keyword in retrieval_keywords)
    
    # State graphs update via dictionaries; merging changes into existing graph state
    return {"needs_retrieval": needs_retrieval}


def retrieve_documents(state: AgentState) -> dict:
    """Queries FAISS database using text questions to populate related context papers."""
    question = state["question"]
    
    # Fix: retriever.invoke requires a clean string query, not a list of strings
    retrieved_docs = retriever.invoke(question)
    
    return {"documents": retrieved_docs}


def generate_answer(state: AgentState) -> dict:
    """Processes final response based on available question and gathered documents."""
    question = state["question"]
    documents = state.get("documents", [])
    
    # Build augmented prompt if structural proof documents exist
    if documents:
        context = "\n\n".join([doc.page_content for doc in documents])
        prompt = f"""Based on the following context, answer the question:
        Context:
        {context}
        
        Question:
        {question}
        
        Answer:
        """
    else:
        # Build generalized non-RAG prompt fallback path
        prompt = f"""Answer the following question:
        Question:
        {question}
        
        Answer:
        """
        
    # Query LLM endpoint model infrastructure
    response = llm.invoke(prompt)
    
    # Fix: Store the actual string text output instead of raw message instances
    return {"ans": response.content}


# ==========================================
# CONDITIONAL ROUTING EDGE LOGIC
# ==========================================

def should_retrieve(state: AgentState) -> str:
    """Calculates conditional branch distribution vector pathways dynamically."""
    if state["needs_retrieval"]:
        return "retrieve"
    else:
        return "generate"


# ==========================================
# COMPILING THE STATE GRAPH SYSTEM
# ==========================================

# Initialize empty configuration canvas architecture
workflow = StateGraph(AgentState)

# Append custom computational components as logical processing Nodes
workflow.add_node("decide_retrieval", decide_retrieval)
workflow.add_node("retrieve_documents", retrieve_documents)
workflow.add_node("generate_answer", generate_answer)

# Declare initialization entry node path pattern
workflow.set_entry_point("decide_retrieval")

# Route processing dynamically from evaluation node using conditional logic
workflow.add_conditional_edges(
    "decide_retrieval",
    should_retrieve,
    {
        "retrieve": "retrieve_documents",
        "generate": "generate_answer"
    }
)

# Connect linear transition path from document gathering to final answer production
workflow.add_edge("retrieve_documents", "generate_answer")

# Mark execution complete upon finishing generating text node answers
workflow.add_edge("generate_answer", END)

# Compile framework map blueprint engine
app = workflow.compile()


# ==========================================
# TEST RUNNING THE COMPILED APPLICATION
# ==========================================
if __name__ == "__main__":
    # Sample initialization question state dictionary mapping elements
    test_input = {"question": "What is the best way to excel at python DSA?", "documents": [], "ans": "", "needs_retrieval": False}
    
    # Invoke running operations engine processes
    final_state = app.invoke(test_input)
    
    print("\n--- EXECUTION SUCCESSFUL ---")
    print(f"Needs Retrieval Flag: {final_state['needs_retrieval']}")
    print(f"Documents Retrieved: {len(final_state['documents'])}")
    print(f"Final Output Response:\n{final_state['ans']}")
