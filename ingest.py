import os
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# --- CONFIG ---
DATA_DIR = "data"
DB_DIR = "chroma_db"
COLLECTION_NAME = "healthcare_docs"

# Mapping: filename -> doc_type, access_level (RBAC as per task)
DOC_MAP = {
    "clinical_guidelines.pdf": ("clinical", "doctor"),
    "drug_formulary.pdf": ("clinical", "doctor"),
    "hospital_policies.pdf": ("admin", "admin"),
    "patient_education.pdf": ("patient", "patient"),
}

def main():
    print("Starting Ingestion...")
    
    # 1. Text Splitter - chunk_size 1000, overlap 200 as per task
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []
    all_metadatas = []
    all_ids = []

    chunk_id = 0

    # 2. Read all PDFs
    for filename in os.listdir(DATA_DIR):
        if not filename.endswith(".pdf"):
            continue
        
        filepath = os.path.join(DATA_DIR, filename)
        doc_type, access_level = DOC_MAP.get(filename, ("general", "patient"))
        
        print(f"Reading {filename} -> doc_type={doc_type}, access={access_level}")
        
        with pdfplumber.open(filepath) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if not text.strip():
                    continue
                
                # 3. Chunking
                chunks = splitter.split_text(text)
                for chunk in chunks:
                    if not chunk.strip():
                        continue
                    all_chunks.append(chunk)
                    all_metadatas.append({
                        "source": filename,
                        "page": page_num,
                        "doc_type": doc_type,
                        "access_level": access_level
                    })
                    all_ids.append(f"chunk_{chunk_id}")
                    chunk_id += 1

    print(f"Total Chunks Created: {len(all_chunks)}")

    # 4. Embeddings - FREE Sentence-Transformers (instead of OpenAI)
    print("Loading embedding model all-MiniLM-L6-v2...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(all_chunks).tolist()
    print(f"Embeddings Done: {len(embeddings)}")

    # 5. ChromaDB - Persistent
    client = chromadb.PersistentClient(path=DB_DIR)
    
    # Delete old collection if exists
    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    # Add in batches
    collection.add(
        documents=all_chunks,
        metadatas=all_metadatas,
        ids=all_ids,
        embeddings=embeddings
    )

    print(f"SUCCESS! Stored {collection.count()} chunks in ChromaDB at ./{DB_DIR}")
    print("Ingestion Complete!")

if __name__ == "__main__":
    main()