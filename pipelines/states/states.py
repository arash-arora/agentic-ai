from typing import TypedDict, Optional

class IngestionState(TypedDict):
    file_path: str
    extracted_text: str
    cleaned_text: str
    source_lang: str
    translated_text: Optional[str] = None