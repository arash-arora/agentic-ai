from core.llms.base_llm import BaseLLM
from core.config import Config

from langchain_groq import ChatGroq
from pydantic import BaseModel

class GroqLLM(BaseLLM):
    def __init__(self):
        super().__init__()
    
    def setup(self, model_name: str, temperature: int = 0):
        llm = ChatGroq(model=model_name, temperature=temperature, api_key=Config.GROQ_API_KEY)
        return llm
    
    def setup_structured(self, model_name: str, pydantic_model: BaseModel, temperature: int = 0):
        llm = self.setup(model_name, temperature)
        llm_with_structure = llm.with_structured_output(schema=pydantic_model)
        return llm_with_structure

    def invoke(self, llm: ChatGroq, system_prompt: str = "", human_messages: list = []) -> str:
        messages = []
        if system_prompt:
            messages.append(
                {
                    "role": "system", 
                    "content": system_prompt
                }
            )

        if human_messages:
            for human_msg in human_messages:
                messages.append(
                    {
                        "role": "user", 
                        "content": human_msg
                    }
                )
        response = llm.invoke(messages)
        return response
        