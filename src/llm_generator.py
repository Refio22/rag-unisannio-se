from typing import Optional
import requests
from src.config import RAGConfig


class OllamaGenerator:
    """Client per la generazione di risposte contestualizzate tramite Ollama."""

    SYSTEM_PROMPT = (
        "Sei un assistente amministrativo dell'Università degli Studi del Sannio. "
        "Rispondi in italiano in modo chiaro, sintetico e preciso basandoti "
        "ESCLUSIVAMENTE sul contesto fornito dai regolamenti universitari. "
        "Se il contesto non contiene informazioni sufficienti per rispondere, "
        "dichiara esplicitamente che l'informazione non è presente nei regolamenti."
    )

    def __init__(self, config: RAGConfig, session: Optional[requests.Session] = None):
        self.config = config
        self.session = session or requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    def build_prompt(self, question: str, context: str) -> str:
        return (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"### Contesto dai Regolamenti:\n{context}\n\n"
            f"### Domanda dello studente:\n{question}\n\n"
            f"### Risposta:"
        )

    def generate(
        self, question: str, context: str, model_override: Optional[str] = None
    ) -> str:
        prompt = self.build_prompt(question, context)
        payload = {
            "model": model_override or self.config.ollama_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "num_ctx": self.config.ollama_num_ctx,
                "num_predict": self.config.ollama_num_predict,
                "temperature": self.config.ollama_temperature,
            },
        }
        response = self.session.post(
            self.config.ollama_url,
            json=payload,
            timeout=self.config.ollama_timeout,
        )
        response.raise_for_status()
        data = response.json()
        answer = data.get("response", "").strip()
        if not answer:
            raise RuntimeError("Risposta vuota ricevuta da Ollama.")
        return answer
