from sentence_transformers import SentenceTransformer
import chromadb


class RetrieverTool:
    def __init__(self, persist_directory: str = "chroma_db", model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the Retriever with Chroma and embedding model."""
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection("medical_docs")
        self.model = SentenceTransformer(model_name)

    def retrieve(self, query: str, k: int = 3):
        """Retrieve top-k most relevant documents for the given query."""
        query_embedding = self.model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=k,
        )

        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]

        return [
            {"document": doc, "score": dist}
            for doc, dist in zip(documents, distances)
        ]