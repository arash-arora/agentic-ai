import os
from typing import List
import chromadb
from chromadb.api.models.Collection import Collection

class DB:
    def __init__(self, persist_dir="./data/chroma_db"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)

    def get_collection(self, collection_name: str):
        existing = [c.name for c in self.client.list_collections()]
        if collection_name in existing:
            collection = self.client.get_collection(collection_name)
        else:
            collection = self.client.create_collection(collection_name)
        return collection
    
    def store_embeddings(self, chunks: List[str], embeddings: List[List[float]], file_path: str, collection: Collection):
        ids = [f"{os.path.splitext(os.path.basename(file_path))[0]}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": file_path, "chunk_id": i} for i in range(len(chunks))]
        collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        print(f"✅ Stored {len(chunks)} chunks from {os.path.basename(file_path)} in Chroma")