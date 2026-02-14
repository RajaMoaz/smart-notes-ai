from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import shutil, os, json, mammoth

# --- CORE LOGIC IMPORTS ---
try:
    from brain import store_chunks, search_notes, delete_from_brain, get_auto_category
    from ingestion import extract_text_and_chunk
except ImportError as e:
    print(f"CRITICAL ERROR: Could not import logic files. Error: {e}")

app = FastAPI(title="Smart Notes AI API")

# Enable CORS for the Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(os.getcwd(), "uploads")
METADATA_PATH = os.path.join(UPLOAD_DIR, "metadata.json")

if not os.path.exists(UPLOAD_DIR): 
    os.makedirs(UPLOAD_DIR)

# Mount the static directory so the PDF viewer can access files directly
# Accessible at: http://127.0.0.1:8000/view-uploads/filename.pdf
app.mount("/view-uploads", StaticFiles(directory=UPLOAD_DIR), name="view-uploads")

# --- HELPERS ---
def get_metadata():
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r") as f: 
                return json.load(f)
        except: 
            return {}
    return {}

def save_metadata(metadata):
    with open(METADATA_PATH, "w") as f: 
        json.dump(metadata, f, indent=4)

# --- ROUTES ---

@app.get("/")
def home():
    return {"status": "online", "message": "SmartNotes AI Backend is running"}

@app.get("/files")
async def list_files():
    """Returns all files on disk combined with their metadata (starred, category)."""
    on_disk = [f for f in os.listdir(UPLOAD_DIR) if not f.endswith(".json") and not f.startswith(".")]
    meta = get_metadata()
    return [{
        "name": f, 
        "file_name": f,
        "is_starred": meta.get(f, {}).get("is_starred", False), 
        "category": meta.get(f, {}).get("category", "General")
    } for f in on_disk]

@app.get("/file-content-formatted/{filename:path}")
async def get_file_content(filename: str):
    """Provides an HTML preview for non-PDF files (Docx, Text)."""
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path): 
        raise HTTPException(status_code=404, detail="File not found")
    
    ext = filename.split('.')[-1].lower()
    try:
        if ext == "docx":
            with open(file_path, "rb") as docx_file:
                return {"html": mammoth.convert_to_html(docx_file).value}
        elif ext == "pdf":
            # For PDFs, the frontend uses PdfPreviewer, but we provide a fallback text view
            return {"html": "<p>PDF Content is best viewed in the interactive viewer.</p>"}
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return {"html": f"<pre style='white-space: pre-wrap;'>{f.read()}</pre>"}
    except Exception as e:
        return {"html": f"Error rendering preview: {str(e)}"}

@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Handles file saving and triggers the AI indexing background task."""
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer: 
        shutil.copyfileobj(file.file, buffer)
    
    # Initialize metadata
    meta = get_metadata()
    meta[file.filename] = {"is_starred": False, "category": "Analyzing..."}
    save_metadata(meta)
    
    # Run heavy AI processing in the background to keep the UI responsive
    background_tasks.add_task(process_ingestion, file_path, file.filename)
    return {"message": "Upload successful", "filename": file.filename}

def process_ingestion(file_path: str, filename: str):
    """Background task: Extract text, chunk it, and store in Vector DB."""
    try:
        chunks = extract_text_and_chunk(file_path)
        if chunks:
            store_chunks(chunks, filename)
            
            # Use the first few chunks to determine the category via AI
            sample_text = " ".join([c["text"] for c in chunks[:3]])
            category = get_auto_category(sample_text)
            
            meta = get_metadata()
            if filename in meta:
                meta[filename]["category"] = category
                save_metadata(meta)
    except Exception as e: 
        print(f"❌ Ingestion Error for {filename}: {e}")

@app.get("/search")
async def search(query: str):
    """Semantic search route."""
    results = search_notes(query)
    return {"results": results}

@app.delete("/delete/{filename:path}")
async def delete_file(filename: str):
    """Wipes the file from disk, the metadata JSON, and the Vector Database."""
    # 1. Remove from AI Brain (ChromaDB)
    delete_from_brain(filename)
    
    # 2. Remove physical file
    p = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(p): 
        os.remove(p)
    
    # 3. Update metadata
    meta = get_metadata()
    if filename in meta: 
        del meta[filename]
    save_metadata(meta)
    
    return {"message": f"Successfully deleted {filename}"}

@app.post("/toggle-star/{filename:path}")
async def toggle_star(filename: str):
    """Toggles the 'starred' status of a document."""
    meta = get_metadata()
    if filename in meta:
        current_state = meta[filename].get("is_starred", False)
        meta[filename]["is_starred"] = not current_state
        save_metadata(meta)
        return {"is_starred": meta[filename]["is_starred"]}
    raise HTTPException(status_code=404, detail="File not found in metadata")

if __name__ == "__main__":
    import uvicorn
    # Start the backend server
    uvicorn.run(app, host="127.0.0.1", port=8000)