import re

def clean_extracted_text(text: str) -> str:
    text_wo_images = text.replace("<!-- image -->", "")
    return re.sub(r"\n\s*\n+", "\n", text_wo_images).strip()    
