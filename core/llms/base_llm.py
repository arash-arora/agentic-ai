from abc import abstractmethod, ABC

from pydantic import BaseModel

class BaseLLM(ABC):
    def __init__(self):
        pass
    
    @abstractmethod
    def setup(self, model_name: str):
        pass

    @abstractmethod
    def setup_structured(self, llm, structure: BaseModel):
        pass

    @abstractmethod
    def invoke(self, system_prompt: str = "", human_message: str = ""):
        pass