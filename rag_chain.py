import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
COLLECTION_NAME = "healthcare_docs"

ROLE_ACCESS = {
    "doctor": ["doctor", "admin", "patient"],
    "admin": ["admin", "patient"],
    "patient": ["patient"],
}

SYSTEM_PROMPT = """You are a healthcare document retrieval assistant. Answer ONLY using the context below. Cite sources as [Document Name, Page X]. If not in context, say I_DONT_KNOW. Do not provide medical advice."""

class RAGChain:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=DB_DIR)
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.history = []

    def retrieve(self, query, role, k=5):
        q_emb = self.model.encode([query]).tolist()
        allowed = ROLE_ACCESS.get(role, ["patient"])
        results = self.collection.query(query_embeddings=q_emb, n_results=15)
        filtered = []
        if results["documents"]:
            for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
                if dist > 1.0:
                    continue
                if meta["access_level"] in allowed:
                    filtered.append({"text": doc, "source": meta["source"], "page": meta["page"], "doc_type": meta["doc_type"], "access_level": meta["access_level"], "distance": dist})
                if len(filtered) >= k:
                    break
        return filtered

    def answer(self, query, role):
        docs = self.retrieve(query, role)
        if not docs:
            return "I_DONT_KNOW", [], "No documents accessible for this role."
        context = "\n\n".join([f"[{d['source']}, Page {d['page']}]: {d['text']}" for d in docs])
        best = docs[0]
        answer_text = f"{best['text']}\n\nSource: [{best['source']}, Page {best['page']}]"
        self.history.append({"query": query, "role": role, "answer": answer_text})
        self.history = self.history[-5:]
        return answer_text, docs, context

    def clear_memory(self):
        self.history = []

if __name__ == "__main__":
    rag = RAGChain()
    print("Test as Patient - Post-op care:")
    ans, docs, _ = rag.answer("What is post-surgery care at home?", "patient")
    print(ans[:500])
    print("\nTest as Patient - Metformin (should be blocked):")
    ans2, docs2, _ = rag.answer("What is Metformin dosage?", "patient")
    print(f"Docs found: {len(docs2)}")
    print("\nTest France (should be 0):")
    ans3, docs3, _ = rag.answer("What is the capital of France?", "doctor")
    print(f"Docs found: {len(docs3)}")