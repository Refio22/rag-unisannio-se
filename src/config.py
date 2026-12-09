import os
from dataclasses import dataclass


@dataclass(frozen=True)
class RAGConfig:
    # GitHub & Local Source
    github_repo: str = os.getenv("GITHUB_REPO", "Refio22/rag-unisannio-se")
    github_dir: str = os.getenv("GITHUB_DIR", "Documenti")
    local_docs_dir: str = os.getenv("LOCAL_DOCS_DIR", "Documenti")

    # Apache Solr
    solr_base_url: str = os.getenv(
        "SOLR_BASE_URL", "http://localhost:8983/solr/regolamento_unisannio"
    )
    solr_timeout: float = float(os.getenv("SOLR_TIMEOUT", "10.0"))

    # Embedding Model (Sentence-BERT italiano)
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL", "nickprock/sentence-bert-base-italian-uncased"
    )
    embedding_dim: int = 768

    # Retrieval & SelfOracle (Runtime Confidence Threshold - Stocco & Tonella)
    top_k: int = int(os.getenv("RAG_TOP_K", "3"))
    similarity_threshold: float = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.82"))

    # Ollama Generation
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    ollama_timeout: float = float(os.getenv("OLLAMA_TIMEOUT", "180.0"))
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
    ollama_num_predict: int = int(os.getenv("OLLAMA_NUM_PREDICT", "180"))
    ollama_temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))

    @property
    def solr_query_url(self) -> str:
        return f"{self.solr_base_url}/query"

    @property
    def solr_select_url(self) -> str:
        return f"{self.solr_base_url}/select"

    @property
    def solr_update_url(self) -> str:
        return f"{self.solr_base_url}/update/json/docs?commit=true"
