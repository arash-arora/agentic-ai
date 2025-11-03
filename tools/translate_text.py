from core.llms.groq_llm import GroqLLM
from core.schema.translate_text import TranslatedOutput
from core.enums.enums import LLMModels

class TranslateTextTool:
    def __init__(self, model_name: str = LLMModels.GROQ_LLAMA.value):
        self.llm = GroqLLM()
        self.llm_model = self.llm.setup_structured(
            model_name=model_name, 
            pydantic_model=TranslatedOutput, 
            temperature=0
        )

    def _get_prompt(self, source_lang: str, target_lang: str, text: str) -> str:
        return f"""
        You are a professional translator.
        Translate the following text from {source_lang} to {target_lang}.
        Text:
        {text}

        Only return the translated text, nothing else.
        """

    def translate_text(self, text: str, source_lang: str, target_lang: str = "en") -> str:
        prompt = self._get_prompt(source_lang, target_lang, text)
        response = self.llm.invoke(llm=self.llm_model, system_prompt=prompt)
        return response