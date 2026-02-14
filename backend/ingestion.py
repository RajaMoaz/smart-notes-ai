import os
import pypandoc
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer

def extract_text_and_chunk(file_path):
    """
    Enhanced Loader: Detects file type, extracts text with PAGE NUMBERS, 
    and creates overlapping semantic chunks for precision navigation.
    """
    if not os.path.exists(file_path):
        return []

    ext = os.path.splitext(file_path)[1].lower()
    chunks_with_metadata = []

    try:
        # --- 1. PDF EXTRACTION (Page-by-Page) ---
        if ext == ".pdf":
            page_num = 1
            # Iterate through pages to maintain location context
            for page_layout in extract_pages(file_path):
                page_text = ""
                for element in page_layout:
                    if isinstance(element, LTTextContainer):
                        page_text += element.get_text()
                
                # Chunk the text within this specific page
                if page_text.strip():
                    page_chunks = create_overlapping_chunks(page_text, page_num)
                    chunks_with_metadata.extend(page_chunks)
                page_num += 1

        # --- 2. WORD/DOCX EXTRACTION ---
        elif ext in [".docx", ".doc", ".odt"]:
            # Note: Requires pandoc installed on the system
            full_text = pypandoc.convert_file(file_path, 'plain')
            # Word files don't have hard "pages", so we simulate pages
            chunks_with_metadata = create_overlapping_chunks(full_text, is_simulated=True)

        # --- 3. PLAIN TEXT / MARKDOWN ---
        elif ext in [".md", ".markdown", ".txt"]:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                full_text = f.read()
            chunks_with_metadata = create_overlapping_chunks(full_text, is_simulated=True)

        # --- 4. FALLBACK ---
        else:
            try:
                full_text = pypandoc.convert_file(file_path, 'plain')
                chunks_with_metadata = create_overlapping_chunks(full_text, is_simulated=True)
            except:
                # Last resort fallback for unknown binary files
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    full_text = f.read()
                chunks_with_metadata = create_overlapping_chunks(full_text, is_simulated=True)

        print(f"✅ Extracted {len(chunks_with_metadata)} page-aware chunks from {os.path.basename(file_path)}")
        return chunks_with_metadata

    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return []

def create_overlapping_chunks(text, page_num=1, is_simulated=False):
    """
    Helper to split text into AI-sized segments while preserving 
    metadata like page numbers.
    """
    # Clean up whitespace and newlines
    clean_text = " ".join(text.split())
    words = clean_text.split()
    
    chunk_size = 100 # Approx 100 words per chunk
    overlap = 25    # 25 words overlap to maintain context between chunks
    local_chunks = []

    if not words:
        return []

    # Slide through the word list
    for i in range(0, len(words), chunk_size - overlap):
        segment = " ".join(words[i:i + chunk_size])
        
        if len(segment.strip()) > 20:
            current_page = page_num
            
            # If simulated (Docx/Txt), increment page number every 300 words
            if is_simulated:
                current_page = (i // 300) + 1 
                
            local_chunks.append({
                "text": segment,
                "page": int(current_page) # Ensure integer for ChromaDB
            })
            
    return local_chunks