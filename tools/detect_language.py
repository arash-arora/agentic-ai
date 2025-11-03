from langdetect import detect

class DetectLangTool:
    @staticmethod
    def detect_lang(query: str) -> str:
        """Detect language of the input question."""
        try:
            lang = detect(query)
        except Exception:
            lang = "en"  # fallback

        return lang