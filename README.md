# 🧠 OmniCRAG

A high-performance Corrective Retrieval-Augmented Generation (CRAG) application built with **LangGraph**, **ChromaDB**, and **Streamlit**. 

This system processes layout-heavy documents (PDFs, Word, Excel, CSVs, Text) using layout-aware rendering and Optical Character Recognition (OCR), indexes them into a vector database, and uses a corrective multi-agent graph loop to guarantee grounded, hallucination-free answers with automatic live web fallbacks.

---

## 🛠️ Technology Stack

* **Orchestration**: [LangGraph](https://github.com/langchain-ai/langgraph) (for state management, routing, and self-corrective loops).
* **LLM Engine**: [Groq](https://groq.com/) (running `llama-3.1-8b-instant` for ultra-low latency inference).
* **Vector Database**: [ChromaDB](https://www.trychroma.com/) (persistent local embedding storage).
* **Document Processing**: 
  * `PyMuPDF4LLM` (Layout-aware PDF parsing).
  * `python-docx` (Microsoft Word extraction).
  * `pandas` + `openpyxl` (CSV & Excel tabular indexing).
  * `EasyOCR` (Deep learning Optical Character Recognition for screenshots/scanned images inside files).
* **Embedding Model**: `sentence-transformers` (`all-MiniLM-L6-v2` locally).
* **Search Engine Integration**: [Tavily Search API](https://tavily.com/) (live web fallback).
* **Interface**: [Streamlit](https://streamlit.io/) (modern dark-themed interactive UI).

---

## 📐 Architecture Block Diagram

```text
[1. INGESTION & LOADING]     [2. VECTOR DB WORKSPACE]      [3. LANGGRAPH NODE LOOP]     [4. SELF-CORRECTIVE AGENTS]    [5. STREAMLIT UI]

+--------------------+
| Uploaded Document  |------>+--------------------+
| (PDF/DOCX/CSV/TXT) |       | document_processor |
+--------------------+       | (PyMuPDF4LLM +     |
                             |  EasyOCR Engine)   |-.
                             +--------------------+  \
                                                       \   +----------------------+
                                                        \->| MarkdownSplitter     |
                                                           | (Chunk Size 1000)    |-.
                                                           +----------------------+  \
                                                                                      \   +----------------------+
                                                                                       \->| SentenceTransformer  |
                                                                                          | (all-MiniLM-L6-v2)   |
                                                                                          +----------+-----------+
                                                                                                     |
                                                                                                     v
                                                                                          +----------------------+
                                                                                          | Chroma DB Store      |
                                                                                          | (rag_knowledge_base) |
                                                                                          +----------+-----------+
                                                                                                     |
                                                                                                     v
                                                                                      _______________|_______________
                                                                                     /                               \
                                                                                    /     (LangGraph State Engine)    \
                                                                                   /                                   \
                                                                                  v                                     v
                                                                       +--------------------+                +--------------------+
                                                                       |    RETRIEVER NODE  |                |  GENERATION NODE   |
                                                                       |                    |                |                    |
                                                                       | 1. Query Retrieval |                | 1. Groq Inference  |
                                                                       | 2. Local Database  |                | 2. Strict Context  |
                                                                       | 3. Source Origin   |                | 3. Format Appender |
                                                                       +---------+----------+                +---------+----------+
                                                                                 |                                     |
                                                                                 v                                     v
                                                                       +--------------------+                +--------------------+
                                                                       | REWRITE NODE (LLM) |                | WEB SEARCH NODE    |
                                                                       |                    |                |                    |
                                                                       | 1. Parse Failures  |                | 1. Tavily Search   |
                                                                       | 2. Query Optimizer |                | 2. Web Snippets    |
                                                                       +---------+----------+                +---------+----------+
                                                                                 |                                     |
                                                                                 \                                     /
                                                                                  \                                   /
                                                                                   \    (JSON Validation Grading)    /
                                                                                    \_________________   ___________/
                                                                                                      \ /
                                                                                                       v
                                                                                            +----------+----------+
                                                                                            |  CORRECTIVE AGENTS  |
                                                                                            |                     |
                                                                                            | * Relevance Grader  |
                                                                                            | * Groundedness Guard|
                                                                                            | * Loop Terminate    |
                                                                                            +----------+----------+
                                                                                                       |
                                                                                                       v
                                                                                            +----------+----------+
                                                                                            | STREAMLIT FRONTEND  |
                                                                                            | * Index Analytics   |
                                                                                            | * Chat Bubbles Log  |
                                                                                            | * Reset Collection  |
                                                                                            +---------------------+
```

---

## 🔄 Internal System Workflow

The end-to-end data flow operates through two main pipelines: the **Ingestion Pipeline** and the **Corrective RAG LangGraph Execution Loop**.

### 1. The Ingestion Workflow
1. **File Upload**: The user uploads a file through the Streamlit sidebar.
2. **File Extraction**:
   * **PDF**: `pymupdf4llm` generates markdown pages. If layout images are found, the parser writes them to disk and runs **EasyOCR** on the images, appending the text back into the markdown.
   * **DOCX**: Iterates paragraphs, styling headings, and formats rows/tables cleanly into Markdown syntax.
   * **Tabular (CSV/Excel)**: Uses `pandas` to read data sheets and converts them to formatted markdown tables.
3. **Splitting & Embedding**:
   * The text is chunked into logical markdown blocks by `MarkdownTextSplitter` (size 1000, overlap 150) to preserve paragraph/header boundaries.
   * Chunks are vectorized using the local `all-MiniLM-L6-v2` transformer model.
4. **Vector Database Sync**: Upserts chunks and page numbers metadata into `chromadb`.

### 2. The Self-Corrective RAG Loop
1. **User Query**: The user asks a question in the Streamlit interface.
2. **Retrieve Node**: Queries the local ChromaDB index for the top 2 matching chunks.
3. **Document Relevancy Grading**:
   * Runs the `grade_documents_edge` router using Groq.
   * If the context contains relevant data, it transitions to **generate_answer**.
   * If the context is graded as irrelevant, it transitions to **rewrite_query**.
4. **Query Optimization Loop**:
   * The query optimizer (`rewrite_query`) modifies keywords to make search terms more effective.
   * If the system fails to retrieve relevant data in 2 retries, it switches routing to **web_search**.
5. **Web Search Fallback**:
   * Tavily Search fetches live web results, tagging `source_origin` state as `"web"`.
6. **Synthesized Generation & Footnote Appending**:
   * The LLM creates a concise response based strictly on the retrieved context (from database or Tavily). If the source is `"web"`, it dynamically appends a custom warning notice to the end of the text.
7. **Groundedness Guardrail (Anti-Hallucination)**:
   * Runs `grade_groundedness_edge` to check if the generated answer is strictly grounded in the context.
   * If it passes, it returns the answer. If it fails, it retries optimization, routing to the Web if it reaches the retry limit of 3, preventing any infinite loops.

---

## 🗂️ File Breakdown: What Each File Does

### 1. [`app.py`](file:///C:/Users/adhik/OneDrive/Desktop/CRAG/app.py) (Streamlit User Interface)
* Manages the dark-mode layout, file uploads, and chat interface history.
* **Workspace controller**: Saves uploaded files temporarily, triggers the document processor, and provides a index resetting mechanism (clearing documents by IDs to prevent database reference crashes).
* **Graph Runner**: Prepares initial states, executes the compiled LangGraph workflow, displays running updates, and dynamically badges the output source (`Local Document Collection` or `Tavily Web Index` fallback).

### 2. [`document_processor.py`](file:///C:/Users/adhik/OneDrive/Desktop/CRAG/document_processor.py) (Multimodal Parsing Engine)
* **`parse_pdf`**: Converts PDFs to structural Markdown. If visual images (disclaimers, scanned charts, or screenshots) are found on a page, it automatically triggers **EasyOCR** to transcribe the text inside the image and appends it to the page text.
* **`parse_docx`**: Iterates through Word paragraphs (preserving headers) and parses tables cleanly into Markdown format.
* **`parse_csv_excel`**: Reads tables/spreadsheets using `pandas` and converts them to formatted Markdown tables to maintain database structure.
* **`ingest_complex_document`**: Splits text using a chunk size of `1000` (overlap `150`) and upserts items along with page number metadata into ChromaDB.

### 3. [`agent_rag.py`](file:///C:/Users/adhik/OneDrive/Desktop/CRAG/agent_rag.py) (Corrective RAG LangGraph Router)
* **`retrieve_node`**: Queries the Chroma vector database for the top 2 matching document chunks.
* **`grade_documents_edge`**: Sends retrieved context to Groq to grade relevance. If irrelevant, routes to query rewriter, falling back to Tavily if the query remains unanswerable.
* **`rewrite_node`**: Analyzes the query history and rewrites search terms to optimize indexing.
* **`web_search_node`**: Executes Tavily API lookups to get external context.
* **`generate_node`**: Formulates a response under strict instruction parameters to avoid hallucinating, appending a warning footnote if data originated from the web.
* **`grade_groundedness_edge`**: Performs anti-hallucination checks, verifying if the generated answer is 100% supported by the source text before finishing.

---

## 🚀 Setup & Run Process

### 1. Prerequisites
Ensure you have **Python 3.10+** installed.

### 2. Set Up Environment Variables
Create a file named `.env` in the root directory and add your Groq and Tavily API keys:
```env
GROQ_API_KEY=your-groq-api-key-here
TAVILY_API_KEY=your-tavily-api-key-here
```

### 3. Install Dependencies
Run the following command to install the required libraries:
```bash
pip install -r requirements.txt
```

### 4. Run the Copilot UI
Launch the Streamlit app:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your web browser.
