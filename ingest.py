import os
import re
import torch
import chromadb
from typing import List
from langdetect import detect
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TranslatedOutput:
    translated_text: str
    input_str: str
    source_language: str
    target_language: str

class Ingest:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedding_model: str = "all-MiniLM-L6-v2",
        persist_dir: str = "./chroma_db",
        collection_name: str = "medical_docs",
    ):
        self.converter = DocumentConverter()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n##", "\n#", "\n", ".", " "],
        )
        self.embedder = SentenceTransformer(
            embedding_model, device="cuda" if torch.cuda.is_available() else "cpu"
        )
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0
        )
        self.translator = llm.with_structured_output(TranslatedOutput)

        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection_name = collection_name
        self.create_collection()

    def translate_text(self, text: str, source_lang: str, target_lang: str = "en") -> str:
        prompt = f"""
        You are a professional translator.
        Translate the following text from {source_lang} to {target_lang}.
        Text:
        {text}

        Only return the translated text, nothing else.
        """

        response = self.translator.invoke([
            {"role": "user", "content": prompt}
        ])

        return response

    def create_collection(self):
        existing = [c.name for c in self.client.list_collections()]
        if self.collection_name in existing:
            self.collection = self.client.get_collection(self.collection_name)
        else:
            self.collection = self.client.create_collection(self.collection_name)

    def clean_extracted_text(self, text: str) -> str:
        text_wo_images = text.replace("<!-- image -->", "")
        return re.sub(r"\n\s*\n+", "\n", text_wo_images).strip()
    
    def lang_detect(self, text: str) -> str:
        lang = detect(text)
        return lang

    def extract_text(self, doc_path: str) -> str:
        extracted_data = self.converter.convert(doc_path).document
        lang = detect(extracted_data.texts[0].text)
        if lang == "en":
            return extracted_data.export_to_markdown()
        else:
            translated_text = self.translate_text(extracted_data.export_to_markdown(), lang, "en")
            return translated_text

    def chunk_text(self, text: str) -> List[str]:
        return self.text_splitter.split_text(text)

    def generate_embeddings(self, chunks: List[str]) -> List[List[float]]:
        return self.embedder.encode(chunks, show_progress_bar=True).tolist()

    def store_embeddings(self, chunks: List[str], embeddings: List[List[float]], doc_path: str):
        ids = [f"{os.path.splitext(os.path.basename(doc_path))[0]}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": doc_path, "chunk_id": i} for i in range(len(chunks))]
        self.collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        print(f"✅ Stored {len(chunks)} chunks from {os.path.basename(doc_path)} in Chroma")

    def process(self, doc_path: str):
        extracted_text = self.extract_text(doc_path)
        cleaned_text = self.clean_extracted_text(extracted_text)
        chunks = self.chunk_text(cleaned_text)
        embeddings = self.generate_embeddings(chunks)
        self.store_embeddings(chunks, embeddings, doc_path)
        return {"chunks": chunks, "embeddings": embeddings}


if __name__ == "__main__":
    from glob import glob

    pdf_paths = glob("./docs/*.pdf")
    ingest = Ingest()

    for pdf_path in pdf_paths:
        ingest.process(pdf_path)

    print("✅ All documents processed and stored in Chroma.")
