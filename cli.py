from src.config import RAGConfig
from src.embedding_service import EmbeddingService
from src.llm_generator import OllamaGenerator
from src.rag_pipeline import RAGPipeline
from src.solr_client import SolrClient


def main() -> None:
    config = RAGConfig()
    print(f"Inizializzazione RAG (Modello LLM: {config.ollama_model})...")
    embedder = EmbeddingService(config.embedding_model_name)
    solr = SolrClient(config)
    generator = OllamaGenerator(config)
    pipeline = RAGPipeline(config, embedder, solr, generator)

    while True:
        question = input("\nInserisci la tua domanda (oppure 'esci'): ").strip()
        if question.lower() in {"esci", "exit", "quit"}:
            break
        if not question:
            continue

        res = pipeline.ask(question)
        print(f"\nRisposta:\n{res.answer}")
        print(f"\n--- Metriche & Fonti (Interpretability) ---")
        print(f"Top Score: {res.top_score:.4f} | Abstained (SelfOracle): {res.abstained} | Fallback: {res.fallback_triggered}")
        print(f"Tempi -> Retrieval: {res.retrieval_time_sec}s | Generazione: {res.generation_time_sec}s | Totale: {res.total_time_sec}s")
        for src in res.sources:
            print(f"  - [{src.doc_id}] {src.title} (score={src.score:.4f})")


if __name__ == "__main__":
    main()