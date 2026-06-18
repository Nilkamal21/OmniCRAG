import os
import pymupdf4llm
from langchain_text_splitters import MarkdownTextSplitter
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

# Try to import docx for Word document parsing
try:
    import docx
except ImportError:
    docx = None

# Explicitly disable the deep learning layout engine globally to avoid Windows ONNX crashes
import re

# Explicitly disable the deep learning layout engine globally to avoid Windows ONNX crashes
pymupdf4llm.use_layout(False)

# Initialize EasyOCR reader lazily to avoid heavy imports on startup
ocr_reader = None

def get_ocr_reader():
    global ocr_reader
    if ocr_reader is None:
        import easyocr
        print("[OCR] Initializing EasyOCR Reader (English)...")
        ocr_reader = easyocr.Reader(['en'])
    return ocr_reader

# Initialize DB connections
chroma_client = chromadb.PersistentClient(path="./chroma_db")
embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma_client.get_or_create_collection(
    name="rag_knowledge_base", 
    embedding_function=embedding_model
)

def parse_pdf(file_path: str) -> list:
    """Parses a PDF using layout-aware PyMuPDF4LLM with image extraction and EasyOCR fallback."""
    image_dir = "./extracted_images"
    os.makedirs(image_dir, exist_ok=True)
    
    # Extract layout, tables, and images to markdown
    raw_pages = pymupdf4llm.to_markdown(
        file_path, 
        page_chunks=True, 
        write_images=True, 
        image_path=image_dir
    )
    
    pages = []
    image_pattern = re.compile(r'!\[.*?\]\((.*?)\)')
    
    for page_idx, page_content in enumerate(raw_pages):
        page_text = page_content.get("text", "")
        if not page_text.strip():
            continue
            
        # Extract and run OCR on any image file found on this page
        referenced_images = image_pattern.findall(page_text)
        ocr_texts = []
        
        for img_rel_path in referenced_images:
            # Look up path relative to project Cwd or exact match
            clean_rel = img_rel_path.replace("\\", "/").lstrip("./")
            img_full_path = os.path.join(os.getcwd(), clean_rel)
            if not os.path.exists(img_full_path):
                img_full_path = img_rel_path
                
            if os.path.exists(img_full_path):
                print(f"[OCR] Running OCR on extracted page image: {img_full_path}")
                try:
                    reader = get_ocr_reader()
                    ocr_results = reader.readtext(img_full_path)
                    if ocr_results:
                        detected_text = " ".join([res[1] for res in ocr_results])
                        ocr_texts.append(detected_text)
                except Exception as ocr_err:
                    print(f"[OCR ERROR] Failed to OCR {img_full_path}: {ocr_err}")
                    
        if ocr_texts:
            merged_ocr = "\n".join(ocr_texts)
            page_text += f"\n\n### [OCR EXTRACTED TRANSCRIPT]\n{merged_ocr}\n"
            
        pages.append((page_idx + 1, page_text))
    return pages

def parse_docx(file_path: str) -> list:
    """Parses a Word (.docx) document, extracting text, headings, and formatting tables as Markdown."""
    if not docx:
        print("Warning: 'python-docx' is not installed. Word document parsing is limited.")
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return [(1, f.read())]
            
    doc = docx.Document(file_path)
    content_parts = []
    
    # Simple document ordering parser for paragraphs and tables
    for element in doc.element.body:
        if element.tag.endswith('p'):
            p = docx.text.paragraph.Paragraph(element, doc)
            if p.text.strip():
                # Format headers if paragraph has heading style
                if p.style.name.startswith('Heading'):
                    level = p.style.name.replace('Heading', '').strip()
                    h_hashes = '#' * (int(level) if level.isdigit() else 1)
                    content_parts.append(f"\n{h_hashes} {p.text}\n")
                else:
                    content_parts.append(p.text)
        elif element.tag.endswith('tbl'):
            table = docx.table.Table(element, doc)
            markdown_table = []
            for r_idx, row in enumerate(table.rows):
                row_data = [cell.text.strip().replace('\n', ' ') for cell in row.cells]
                markdown_table.append("| " + " | ".join(row_data) + " |")
                if r_idx == 0:
                    markdown_table.append("|" + "---|"*len(row_data))
            content_parts.append("\n" + "\n".join(markdown_table) + "\n")
            
    full_text = "\n\n".join(content_parts)
    return [(1, full_text)]

def parse_csv_excel(file_path: str) -> list:
    """Parses Excel or CSV files, formatting tabular sheets as Markdown tables."""
    ext = os.path.splitext(file_path)[1].lower()
    markdown_content = ""
    
    try:
        if ext == '.csv':
            df = pd.read_csv(file_path)
            markdown_content = f"### Data Sheet: {os.path.basename(file_path)}\n\n" + df.to_markdown(index=False)
        else:
            # Excel file (xlsx, xls)
            excel_file = pd.ExcelFile(file_path)
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                markdown_content += f"### Data Sheet: {sheet_name}\n\n" + df.to_markdown(index=False) + "\n\n"
    except Exception as e:
        print(f"Error parsing tabular data: {e}")
        
    return [(1, markdown_content)] if markdown_content.strip() else []

def parse_txt(file_path: str) -> list:
    """Parses plain text files."""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return [(1, f.read())]
    except Exception as e:
        print(f"Error reading txt file: {e}")
        return []

def ingest_complex_document(file_path: str):
    """
    Ingests and parses any PDF, Word document, CSV, Excel, or Text file.
    Extracts layouts, tables, and images, and updates the persistent vector store collection.
    """
    if not os.path.exists(file_path):
        print(f"Error: Target path '{file_path}' does not exist.")
        return
        
    ext = os.path.splitext(file_path)[1].lower()
    print(f"\n--- [PROCESSOR] Ingesting layout and tables from: {file_path} ---")
    
    # 1. Parse content based on file type
    if ext == '.pdf':
        pages = parse_pdf(file_path)
    elif ext == '.docx':
        pages = parse_docx(file_path)
    elif ext in ['.csv', '.xlsx', '.xls']:
        pages = parse_csv_excel(file_path)
    elif ext in ['.txt', '.md']:
        pages = parse_txt(file_path)
    else:
        print(f"Unsupported file type '{ext}'. Attempting to parse as plain text.")
        pages = parse_txt(file_path)
        
    processed_documents = []
    processed_metadata = []
    processed_ids = []
    
    text_splitter = MarkdownTextSplitter(chunk_size=1000, chunk_overlap=150)
    
    # 2. Split text and build payload
    for page_num, page_text in pages:
        chunks = text_splitter.split_text(page_text)
        
        for chunk_idx, chunk_text in enumerate(chunks):
            unique_id = f"{os.path.basename(file_path)}_p{page_num}_c{chunk_idx}"
            
            processed_documents.append(chunk_text)
            processed_ids.append(unique_id)
            processed_metadata.append({
                "source": file_path,
                "page": page_num,
                "type": "layout_extracted_markdown"
            })
            
    # 3. Synchronize vector store
    if processed_documents:
        print(f"--- [PROCESSOR] Upserting {len(processed_documents)} structural chunks to ChromaDB ---")
        collection.upsert(
            documents=processed_documents,
            metadatas=processed_metadata,
            ids=processed_ids
        )
        print("--- [PROCESSOR] Synchronization Complete ---")
    else:
        print("--- [PROCESSOR] Warning: No readable structural components found inside document target ---")

if __name__ == "__main__":
    pass