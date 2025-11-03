from docling.document_converter import DocumentConverter

class Extractor:
    def __init__(self):
        self.converter = DocumentConverter()

    def run(self, file_path: str) -> str:
        extracted_data = self.converter.convert(file_path).document
        return extracted_data.export_to_markdown()