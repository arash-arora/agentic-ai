import os
import logging

from langdetect import detect
from retrieve import Retriever
from typing import TypedDict, List
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define the RAG state schema
class RAGState(TypedDict):
    question: str
    docs: List[dict]
    context: str
    answer: str
    source_language: str
    target_language: str
    translated_question: str


class AgenticRAG:
    def __init__(
        self,
        model: str = "qwen/qwen3-32b",
        temperature: float = 0,
        api_key: str = "",
        persist_dir: str = "chroma_db",
    ):
        self.api_key = api_key
        self.llm = ChatGroq(model=model, temperature=temperature, api_key=api_key)
        self.retriever = Retriever(persist_directory=persist_dir)
        self.graph = self.build_graph()  # builds and compiles the LangGraph flow

    def build_graph(self):
        graph = StateGraph(RAGState)

        # Define nodes
        graph.add_node("lang_detect", self.detect_lang)
        graph.add_node("translate_in", lambda s: self.translate_text(s, direction="input"))
        graph.add_node("retrieve", self.retrieve_docs)
        graph.add_node("generate", self.generate_answer)
        graph.add_node("translate_out", lambda s: self.translate_text(s, direction="output"))

        # Define the flow connections
        graph.add_edge(START, "lang_detect")
        graph.add_edge("lang_detect", "translate_in")
        graph.add_edge("translate_in", "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "translate_out")
        graph.add_edge("translate_out", END)

        # Compile the workflow
        return graph.compile()

    def detect_lang(self, state: RAGState) -> RAGState:
        """Detect language of the input question."""
        try:
            text = state["question"]
            lang = detect(text)
            state["source_language"] = lang
        except Exception:
            state["source_language"] = "en"  # fallback

        logger.info(f"Detected source language: {state['source_language']}")
        return state

    def translate_text(self, state: RAGState, direction: str = "input") -> RAGState:
        """Translate text either from input → English or output → source language."""
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=self.api_key,
            temperature=0,
        )

        if direction == "input":
            text_to_translate = state["question"]
            src_lang = state["source_language"]
            tgt_lang = state["target_language"]
        else:
            text_to_translate = state["answer"]
            src_lang = state["target_language"]
            tgt_lang = state["source_language"]

        # If already in English or same language, skip translation
        if src_lang == tgt_lang or src_lang.startswith(tgt_lang):
            return state

        prompt = f"""
        You are a professional translator.
        Translate the following text from {src_lang} to {tgt_lang}.
        Text:
        {text_to_translate}
        Only return the translated text.
        """

        response = llm.invoke([{"role": "user", "content": prompt}])
        translated_text = response.content.strip()

        if direction == "input":
            state["translated_question"] = translated_text
            state["question"] = translated_text
        else:
            state["answer"] = translated_text

        logger.info(f"Translated {text_to_translate[:10]} -> ({direction}): {translated_text}...")

        return state

    def retrieve_docs(self, state: RAGState) -> RAGState:
        """Retrieve top-k relevant docs and construct context."""
        query = state.get("translated_question") or state["question"]
        docs = self.retriever.retrieve(query, k=5)
        context = "\n\n".join([doc["document"] for doc in docs])

        state["docs"] = docs
        state["context"] = context
        logger.info(f"Retrieved {len(docs)} documents for the query.")
        return state

    def generate_answer(self, state: RAGState) -> RAGState:
        """Generate an answer using Qwen model via Groq."""
        context = state["context"]
        question = state["question"]

        prompt = f"""
        You are a medical assistant. Use the provided context to answer the question accurately.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """

        response = self.llm.invoke(
            [
                {"role": "system", "content": "You are a knowledgeable medical AI assistant."},
                {"role": "user", "content": prompt},
            ]
        )

        state["answer"] = response.content.strip()
        logger.info(f"Generated answer: {state['answer'][:50]}...")
        return state

    def ask(self, question: str) -> str:
        """Execute the LangGraph pipeline for the given question."""
        initial_state: RAGState = {
            "question": question,
            "docs": [],
            "context": "",
            "answer": "",
            "source_language": "",
            "target_language": "en",
            "translated_question": "",
        }
        final_state = self.graph.invoke(initial_state)
        return final_state["answer"]

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    agent = AgenticRAG(api_key=api_key)

    while True:
        question = input("\n🩺 Ask a medical question: ")
        answer = agent.ask(question)
        print("\n--- 🧠 Final Answer ---\n")
        print(answer)
        keep_running = input("\nPress c to continue: ")
        if keep_running != "c":
            break

