import torch
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self):
        pass

    def setup(self, model_name: str) -> SentenceTransformer:
        return SentenceTransformer(
            model_name, 
            device="cuda" if torch.cuda.is_available() else "cpu"
        )