import pytest
import requests
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel
from src.config import RAGConfig
from src.embedding_service import EmbeddingService
from src.llm_generator import OllamaGenerator
from src.rag_pipeline import RAGPipeline
from src.solr_client import SolrClient


class LocalOllamaJudge(DeepEvalBaseLLM):
    """Adapter DeepEvalBaseLLM compatibile con tutte le versioni di Ollama locale."""

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        super().__init__(model_name)

    def load_model(self):
        return self.model_name

    def generate(self, prompt: str, schema: BaseModel = None) -> str:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": "15m",
            "options": {"temperature": 0.0, "num_ctx": 2048},
        }
        resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=180.0)
        resp.raise_for_status()
        text = resp.json().get("response", "").strip()
        if schema is not None:
            return schema.model_validate_json(text)
        return text

    async def a_generate(self, prompt: str, schema: BaseModel = None) -> str:
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return f"Ollama ({self.model_name})"


def services_ready(config: RAGConfig) -> bool:
    try:
        s = requests.get(f"{config.solr_select_url}?q=*:*&rows=0", timeout=5.0)
        o = requests.get("http://localhost:11434", timeout=5.0)
        return s.status_code == 200 and o.status_code == 200
    except requests.RequestException:
        return False


@pytest.mark.slow
def test_deepeval_faithfulness_and_relevancy():
    """
    Valutazione LLM-as-a-Judge tramite DeepEval (Slide 76):
    verifica Faithfulness (anti-hallucination) e Answer Relevancy con Ollama locale.
    """
    config = RAGConfig()
    if not services_ready(config):
        pytest.skip("Solr o Ollama non attivi: salto valutazione DeepEval end-to-end.")

    embedder = EmbeddingService(config.embedding_model_name)
    solr = SolrClient(config)
    generator = OllamaGenerator(config)
    pipeline = RAGPipeline(config, embedder, solr, generator)

    question = "Cosa sai dirmi sulla prova finale di Ingegneria Informatica?"
    res = pipeline.ask(question)
    assert not res.abstained and not res.fallback_triggered

    contexts = [
        " ".join(src.content) if isinstance(src.content, list) else str(src.content)
        for src in res.sources
    ]

    judge_llm = LocalOllamaJudge(model_name=config.ollama_model)
    test_case = LLMTestCase(
        input=question,
        actual_output=res.answer,
        retrieval_context=contexts,
    )

    faithfulness = FaithfulnessMetric(threshold=0.5, model=judge_llm, include_reason=True)
    relevancy = AnswerRelevancyMetric(threshold=0.5, model=judge_llm, include_reason=True)

    faithfulness.measure(test_case)
    relevancy.measure(test_case)

    print(f"\n[DeepEval] Faithfulness Score: {faithfulness.score:.2f} | Reason: {faithfulness.reason}")
    print(f"[DeepEval] Answer Relevancy Score: {relevancy.score:.2f} | Reason: {relevancy.reason}")

    assert faithfulness.score >= 0.5, f"Faithfulness bassa: {faithfulness.reason}"
    assert relevancy.score >= 0.5, f"Relevancy bassa: {relevancy.reason}"
