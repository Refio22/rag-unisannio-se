import hashlib
from pathlib import Path
import time
from typing import List, Tuple
import requests
from src.config import RAGConfig
from src.document_processor import DocumentProcessor
from src.embedding_service import EmbeddingService
from src.solr_client import SolrClient


def compute_git_blob_sha(data: bytes) -> str:
    """Calcola lo stesso SHA-1 usato dall'API GitHub per garantire l'idempotenza."""
    header = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(header + data).hexdigest()


def fetch_pdf_sources(config: RAGConfig) -> List[Tuple[str, str, bytes]]:
    """Restituisce lista di (name, sha, pdf_bytes) da cartella locale o da GitHub."""
    local_dir = Path(config.local_docs_dir)
    if local_dir.exists() and any(local_dir.glob("*.pdf")):
        pdf_paths = sorted(local_dir.glob("*.pdf"))
        print(f"Trovati {len(pdf_paths)} regolamenti PDF nella cartella locale '{local_dir}'.")
        return [
            (p.name, compute_git_blob_sha(p.read_bytes()), p.read_bytes())
            for p in pdf_paths
        ]

    api_url = f"https://api.github.com/repos/{config.github_repo}/contents/{config.github_dir}"
    resp = requests.get(api_url, timeout=config.solr_timeout)
    resp.raise_for_status()
    files = resp.json()

    pdf_files = [f for f in files if isinstance(f, dict) and f.get("name", "").endswith(".pdf")]
    print(f"Trovati {len(pdf_files)} regolamenti PDF su GitHub ({config.github_repo}).")

    sources: List[Tuple[str, str, bytes]] = []
    for pdf in pdf_files:
        pdf_resp = requests.get(pdf["download_url"], timeout=config.solr_timeout * 2)
        pdf_resp.raise_for_status()
        sources.append((pdf["name"], pdf["sha"], pdf_resp.content))
    return sources


def run_indexing() -> None:
    t0 = time.perf_counter()
    config = RAGConfig()
    processor = DocumentProcessor()
    embedder = EmbeddingService(config.embedding_model_name)
    solr = SolrClient(config)

    sources = fetch_pdf_sources(config)
    total_indexed = 0

    for name, sha, pdf_bytes in sources:
        if solr.is_file_up_to_date(sha):
            print(f"[SKIP] {name} già aggiornato (sha={sha[:7]}).")
            continue

        raw_text = processor.extract_text_from_pdf_bytes(pdf_bytes)
        chunks = processor.parse_articles(raw_text, name, sha)
        if not chunks:
            print(f"[WARN] Nessun articolo estratto da {name}.")
            continue

        embeddings = embedder.encode_batch([c.embedding_text for c in chunks])
        count = solr.index_chunks_batch(chunks, embeddings)
        total_indexed += count
        print(f"[OK] Indicizzati {count} articoli da {name}.")

    elapsed = time.perf_counter() - t0
    print(f"Completato: {total_indexed} nuovi articoli indicizzati in {elapsed:.2f}s.")


if __name__ == "__main__":
    run_indexing()