from core.db import DB
from tools.extractor import Extractor
from tools.embedder import EmbedderTool
from tools.detect_language import DetectLangTool
from tools.translate_text import TranslateTextTool
from utils.sanitize import clean_extracted_text
from utils.chunk_text import chunk_text

class IngestionPipeline:
    def __init__(self):
        self.extractor_tool = Extractor()
        self.embedder_tool = EmbedderTool()
        self.language_detector_tool = DetectLangTool()
        self.translator_tool = TranslateTextTool()
        
        self.db = DB()
        self.collection = self.db.get_collection(collection_name="medical_docs")
    
    async def run(self, file_path: str):
        extracted_text = self.extractor_tool.run(file_path)
        clean_text = clean_extracted_text(extracted_text)
        chunks = chunk_text(clean_text)
        embeddings = self.embedder_tool.generate_embeddings(chunks)
        self.db.store_embeddings(chunks=chunks, embeddings=embeddings, file_path=file_path, collection=self.collection)
        return {"chunks": chunks, "embeddings": embeddings}


