import time
from dataclasses import dataclass, field
from typing import List, Optional
import requests
from src.config import RAGConfig
from src.embedding_service import EmbeddingService
from src.llm_generator import OllamaGenerator
from src.solr_client import RetrievedDocument, SolrClient


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: List[RetrievedDocument] = field(default_factory=list)
    top_score: float = 0.0
    abstained: bool = False
    fallback_triggered: bool = False
    retrieval_time_sec: float = 0.0
    generation_time_sec: float = 0.0
    total_time_sec: float = 0.0


class RAGPipeline:
    """
    Pipeline RAG completa con:
    - SelfOracle (runtime confidence check per domande fuori dominio)
    - Graceful Degradation (fallback se il servizio LLM non risponde)
    - Interpretabilità (tracciamento fonti, score e latenze)
    """

    OUT_OF_DOMAIN_MESSAGE = (
        "Non ho trovato articoli sufficientemente pertinenti nei regolamenti universitari "
        "indicizzati per rispondere con certezza a questa domanda."
    )

    def __init__(
        self,
        config: RAGConfig,
        embedder: EmbeddingService,
        solr: SolrClient,
        generator: OllamaGenerator,
    ):
        self.config = config
        self.embedder = embedder
        self.solr = solr
        self.generator = generator

    def ask(
        self,
        question: str,
        use_top_k_context: int = 1,
        model_override: Optional[str] = None,
    ) -> RAGResponse:
        if not question or not question.strip():
            raise ValueError("La domanda non può essere vuota.")

        t_start = time.perf_counter()

        # 1. Fase di Retrieval (Embedding + k-NN Solr)
        t_ret_start = time.perf_counter()
        query_vec = self.embedder.encode_query(question)
        docs = self.solr.search_knn(query_vec, top_k=self.config.top_k)
        t_retrieval = time.perf_counter() - t_ret_start

        if not docs:
            return RAGResponse(
                question=question,
                answer=self.OUT_OF_DOMAIN_MESSAGE,
                sources=[],
                top_score=0.0,
                abstained=True,
                retrieval_time_sec=round(t_retrieval, 3),
                total_time_sec=round(time.perf_counter() - t_start, 3),
            )

        top_doc = max(docs, key=lambda d: d.score)

        # 2. SelfOracle (Runtime Confidence Check - Stocco & Tonella)
        # Blocca le domande fuori dominio prima di invocare l'LLM
        if top_doc.score < self.config.similarity_threshold:
            return RAGResponse(
                question=question,
                answer=self.OUT_OF_DOMAIN_MESSAGE,
                sources=docs,
                top_score=top_doc.score,
                abstained=True,
                retrieval_time_sec=round(t_retrieval, 3),
                total_time_sec=round(time.perf_counter() - t_start, 3),
            )

        # 3. Costruzione contesto (ordinato per score decrescente)
        sorted_docs = sorted(docs, key=lambda d: d.score, reverse=True)
        selected_docs = sorted_docs[:max(1, use_top_k_context)]
        context = "\n\n".join(
            f"[{d.doc_id} - {d.title}]: {d.content}" for d in selected_docs
        )

        # 4. Fase di Generazione con Fault Tolerance (SOA QoS)
        t_gen_start = time.perf_counter()
        fallback = False
        try:
            answer = self.generator.generate(
                question=question, context=context, model_override=model_override
            )
        except (requests.RequestException, RuntimeError) as exc:
            fallback = True
            answer = (
                f"[Servizio LLM non disponibile: {exc}]\n"
                f"Estratto più pertinente trovato ({top_doc.doc_id} - {top_doc.title}):\n"
                f"{top_doc.content}"
            )
        t_generation = time.perf_counter() - t_gen_start

        return RAGResponse(
            question=question,
            answer=answer,
            sources=selected_docs,
            top_score=top_doc.score,
            abstained=False,
            fallback_triggered=fallback,
            retrieval_time_sec=round(t_retrieval, 3),
            generation_time_sec=round(t_generation, 3),
            total_time_sec=round(time.perf_counter() - t_start, 3),
        )
