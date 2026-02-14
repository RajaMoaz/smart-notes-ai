from ingestion import extract_text_and_chunk
from brain import store_chunks, search_notes
import os

# 1. Configuration
FILE_NAME = "test.pdf" # Ensure this file exists in your backend folder!

if os.path.exists(FILE_NAME):
    # 2. Extract and Chunk
    print("Reading file...")
    chunks = extract_text_and_chunk(FILE_NAME)

    # 3. Store in Vector DB
    print("Vectorizing and storing (this might take a few seconds)...")
    store_chunks(chunks, FILE_NAME)

    # 4. Perform a Smart Search
    # TRY THIS: Search for a concept, not just a keyword!
    user_query = input("\nAsk something about your PDF: ")
    results = search_notes(user_query)

    print("\n--- AI SEARCH RESULTS ---")
    for i, doc in enumerate(results['documents'][0]):
        source = results['metadatas'][0][i]['source']
        print(f"Result {i+1} (from {source}):")
        print(f"Content: {doc[:300]}...") # Showing snippet
        print("-" * 30)
else:
    print(f"Error: Please place '{FILE_NAME}' in the backend folder.")