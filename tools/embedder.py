from core.embedder.embedder import Embedder
from core.enums.enums import EmbedderModels

from typing import List

class EmbedderTool:
    def __init__(self, model_name: str = EmbedderModels.MINILM.value):
        self.embedder = Embedder()
        self.embedder_model = self.embedder.setup(model_name=model_name)
    
    def generate_embeddings(self, chunks: List[str]) -> List[List[float]]:
        return self.embedder_model.encode(chunks, show_progress_bar=True).tolist()
    
    

