import PyPDF2
import os

def extract_text_from_pdf(file_path: str) -> list[dict]:
    """
    Reads a PDF file and extracts text page by page.
    Returns a list of dictionaries with page numbers and text.
    Example output: [{"page": 1, "text": "Hello World..."}, ...]
    """
    pages_data = []
    
    if not os.path.exists(file_path):
        print(f"[PDF ERROR] File not found: {file_path}")
        return pages_data
        
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            num_pages = len(reader.pages)
            
            for page_num in range(num_pages):
                page = reader.pages[page_num]
                text = page.extract_text() or ""
                # Clean up whitespace and newlines
                clean_text = " ".join(text.split())
                if clean_text.strip():
                    pages_data.append({
                        "page": page_num + 1,
                        "text": clean_text
                    })
    except Exception as e:
        print(f"[PDF ERROR] Failed to extract PDF text from {file_path}: {e}")
        
    return pages_data

def chunk_document(pages_data: list[dict], chunk_size: int = 700, chunk_overlap: int = 150) -> list[dict]:
    """
    Splits extracted PDF text into smaller, overlapping chunks while retaining page citations.
    Each chunk is a dictionary containing:
    - 'text': The text content of the chunk
    - 'page': The source page number (or range of pages)
    """
    chunks = []
    
    for page_entry in pages_data:
        page_num = page_entry["page"]
        text = page_entry["text"]
        
        # If the page text is smaller than chunk size, just add it as a single chunk
        if len(text) <= chunk_size:
            chunks.append({
                "text": text,
                "page": page_num
            })
            continue
            
        start = 0
        while start < len(text):
            end = start + chunk_size
            
            # Slice text
            chunk_slice = text[start:end]
            
            # Attempt to align the boundary with a complete word to avoid chopping mid-word
            if end < len(text):
                last_space = chunk_slice.rfind(" ")
                if last_space > chunk_size // 2:  # Only snap to word boundary if it's reasonably large
                    chunk_slice = chunk_slice[:last_space]
                    end = start + last_space
            
            # Record chunk
            if chunk_slice.strip():
                chunks.append({
                    "text": chunk_slice.strip(),
                    "page": page_num
                })
                
            # Slide window forward by chunk_size minus the overlap
            start += (chunk_size - chunk_overlap)
            
    return chunks
