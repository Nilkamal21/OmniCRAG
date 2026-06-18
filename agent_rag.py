import os
import json
from typing import List, Dict, Any, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# LangChain & LangGraph Core
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END

# Vector Database
import chromadb
from chromadb.utils import embedding_functions

# 1. Load Environment & Initialize Clients
load_dotenv()

groq_api_key = os.environ.get("GROQ_API_KEY")
tavily_api_key = os.environ.get("TAVILY_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set. Please set it in your .env file.")
if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY environment variable is not set. Please set it in your .env file.")

# Set Tavily API key explicitly in environment for the tool
os.environ["TAVILY_API_KEY"] = tavily_api_key

llm = ChatGroq(
    model="llama-3.1-8b-instant", 
    temperature=0.0, 
    groq_api_key=groq_api_key
)
web_search_tool = TavilySearch()

# 2. Define Shared Graph State Schema (Added source_origin tracking)
class GraphState(TypedDict):
    query: str
    current_search_query: str
    retrieved_docs: List[str]
    draft_answer: str
    retry_count: int
    source_origin: Literal["local", "web"] # Explicitly tracks where context came from

# 3. Vector Database Workspace Init
chroma_client = chromadb.PersistentClient(path="./chroma_db")
embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma_client.get_or_create_collection(
    name="rag_knowledge_base", 
    embedding_function=embedding_model
)

# =====================================================================
# GRAPH NODES
# =====================================================================

def retrieve_node(state: GraphState) -> Dict[str, Any]:
    print(f"\n--- [NODE] Querying Vector Store for: '{state['current_search_query']}' ---")
    
    results = collection.query(query_texts=[state["current_search_query"]], n_results=2)
    found_docs = results['documents'][0] if results and 'documents' in results and results['documents'] else []
    
    if not found_docs:
        found_docs = ["No direct matches found in the local vector database."]
        
    return {
        "retrieved_docs": found_docs,
        "source_origin": "local" # Default to local database origin tag
    }


def web_search_node(state: GraphState) -> Dict[str, Any]:
    print(f"\n--- [NODE] Local DB Exhausted. Querying Live Web via Tavily for: '{state['current_search_query']}' ---")
    
    search_results = web_search_tool.invoke({"query": state["current_search_query"]})
    
    # Standard clean type checking payload parser for Tavily
    if isinstance(search_results, str):
        web_docs = [search_results]
    elif isinstance(search_results, dict) and "results" in search_results:
        web_docs = [res.get("content", "") for res in search_results["results"]]
    else:
        web_docs = [str(search_results)]
    
    return {
        "retrieved_docs": web_docs,
        "retry_count": state["retry_count"] + 1,
        "source_origin": "web" # Mark origin state explicitly as web!
    }


def generate_node(state: GraphState) -> Dict[str, Any]:
    print(f"\n--- [NODE] Synthesizing Grounded Response ---")
    context = "\n".join(state["retrieved_docs"])
    
    system_prompt = (
        "You are a helpful, factual assistant. Answer the user's query using ONLY the provided context.\n"
        "If the context does not contain enough information to answer, explicitly state that.\n"
        "Be concise, direct, and factual. Do not hallucinate."
    )
    user_prompt = f"Context:\n{context}\n\nQuery: {state['query']}"
    
    response = llm.invoke([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
    answer = response.content.strip()
    
    # DYNAMIC CONDITIONAL FOOTNOTE APPENDER
    # If our tracking key shows the data source flipped to the web, we anchor the custom notice
    if state.get("source_origin") == "web":
        answer += "\n\n> ⚠️ **Note:** *The answer was not found in the doc, so the result is from web search.*"
        
    return {"draft_answer": answer}


def rewrite_node(state: GraphState) -> Dict[str, Any]:
    print(f"\n--- [NODE] Optimizing Query Expression (Attempt {state['retry_count'] + 1}) ---")
    
    system_prompt = (
        "You are an AI search query optimizer. Your job is to analyze a failing search query "
        "and rewrite it to be more effective for a search engine index lookup.\n"
        "Focus on core keywords, synonyms, and technical concepts. Do not include commentary, "
        "just return the raw optimized search query string."
    )
    user_prompt = f"Original query: {state['query']}\nLast attempted query: {state['current_search_query']}"
    
    response = llm.invoke([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
    new_query = response.content.strip().strip('"\'')
    
    print(f"--- [REWRITE] Optimized search string: '{new_query}' ---")
    return {
        "current_search_query": new_query,
        "retry_count": state["retry_count"] + 1
    }


# =====================================================================
# CONDITIONAL ROUTING EDGES
# =====================================================================

def grade_documents_edge(state: GraphState) -> Literal["generate", "rewrite", "web_search"]:
    print(f"--- [ROUTER] Grading Document Relevance ---")
    context = "\n".join(state["retrieved_docs"])
    
    class DocumentScore(BaseModel):
        score: Literal["yes", "no"] = Field(description="Is the context relevant to answering the query?")
        
    structured_llm = llm.with_structured_output(DocumentScore)
    system_prompt = "Assess whether the retrieved documents contain information relevant to the user query. Respond in strict JSON format."
    user_prompt = f"User Query: {state['query']}\n\nRetrieved Documents:\n{context}"
    
    try:
        result = structured_llm.invoke([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
        print(f"--- [JUDGEMENT] Context Relevant? -> {result.score.upper()} ---")
        if result.score == "yes":
            return "generate"
    except Exception as e:
        print(f"Grading error: {e}")
        try:
            # Fallback JSON parsing
            fallback_prompt = (
                f"{system_prompt}\n\n"
                "Respond with ONLY a JSON object: {\"score\": \"yes\"} or {\"score\": \"no\"}.\n"
                f"Query: {state['query']}\nDocuments: {context}"
            )
            response = llm.invoke(fallback_prompt)
            raw_text = response.content.strip().replace("```json", "").replace("```", "")
            data = json.loads(raw_text)
            print(f"--- [FALLBACK JUDGEMENT] Context Relevant? -> {str(data.get('score')).upper()} ---")
            if data.get("score") == "yes":
                return "generate"
        except Exception as fe:
            print(f"Fallback grading failed: {fe}")
        
    if state["retry_count"] >= 2:
        return "web_search"
    return "rewrite"


def grade_groundedness_edge(state: GraphState) -> Literal["complete", "rewrite", "web_search"]:
    print(f"--- [ROUTER] Running Anti-Hallucination Guardrail Check ---")
    context = "\n".join(state["retrieved_docs"])
    
    class GroundedScore(BaseModel):
        grounded: Literal["yes", "no"] = Field(description="Is the answer 100% supported by the context without assumptions?")
        
    structured_llm = llm.with_structured_output(GroundedScore)
    system_prompt = "Verify if the generated answer is strictly supported by the context document blocks. Respond in strict JSON format."
    user_prompt = f"Context Documents:\n{context}\n\nGenerated Answer:\n{state['draft_answer']}"
    
    try:
        result = structured_llm.invoke([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
        print(f"--- [JUDGEMENT] Safely Grounded? -> {result.grounded.upper()} ---")
        if result.grounded == "yes":
            return "complete"
    except Exception as e:
        print(f"Groundedness checking error: {e}")
        try:
            # Fallback JSON parsing
            fallback_prompt = (
                f"{system_prompt}\n\n"
                "Respond with ONLY a JSON object: {\"grounded\": \"yes\"} or {\"grounded\": \"no\"}.\n"
                f"Context: {context}\nAnswer: {state['draft_answer']}"
            )
            response = llm.invoke(fallback_prompt)
            raw_text = response.content.strip().replace("```json", "").replace("```", "")
            data = json.loads(raw_text)
            print(f"--- [FALLBACK JUDGEMENT] Safely Grounded? -> {str(data.get('grounded')).upper()} ---")
            if data.get("grounded") == "yes":
                return "complete"
        except Exception as fe:
            print(f"Fallback groundedness check failed: {fe}")
        
    if state.get("source_origin") == "web" or state["retry_count"] >= 3:
        # Prevent infinite loops if web search fallback itself is not fully grounded
        print("--- [ROUTER] Maximum retries or web search fallback completed. Halting to avoid loop. ---")
        return "complete"
        
    if state["retry_count"] >= 2:
        return "web_search"
    return "rewrite"


# =====================================================================
# GRAPH DEFINITION AND COMPILATION
# =====================================================================

workflow = StateGraph(GraphState)

workflow.add_node("retrieve_docs", retrieve_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate_answer", generate_node)
workflow.add_node("rewrite_query", rewrite_node)

workflow.set_entry_point("retrieve_docs")

workflow.add_conditional_edges(
    "retrieve_docs",
    grade_documents_edge,
    {
        "generate": "generate_answer",
        "rewrite": "rewrite_query",
        "web_search": "web_search"
    }
)

workflow.add_conditional_edges(
    "generate_answer",
    grade_groundedness_edge,
    {
        "complete": END,
        "rewrite": "rewrite_query",
        "web_search": "web_search"
    }
)

workflow.add_edge("rewrite_query", "retrieve_docs")
workflow.add_edge("web_search", "generate_answer")

app = workflow.compile()


if __name__ == "__main__":
    print("Corrective RAG LangGraph workflow is successfully compiled and ready.")