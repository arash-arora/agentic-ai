from pydantic import BaseModel

class TranslatedOutput(BaseModel):
    input_str: str
    translated_text: str
    source_language: str
    target_language: str