import os


class Config:
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY")