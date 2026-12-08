import time
import requests
from src.config import RAGConfig
from src.document_processor import DocumentProcessor
from src.embedding_service import EmbeddingService
from src.solr_client import SolrClient


def run_indexing() -> None:
    t0 = time.perf_counter()
    config = RAGConfig()
    processor = DocumentProcessor()
    embedder = EmbeddingService(config.embedding_model_name)
    solr = SolrClient(config)

    api_url = f"https://api.github.com/repos/{config.github_repo}/contents/{config.github_dir}"
    resp = requests.get(api_url, timeout=config.solr_timeout)
    resp.raise_for_status()
    files = resp.json()

    pdf_files = [f for f in files if isinstance(f, dict) and f.get("name", "").endswith(".pdf")]
    print(f"Trovati {len(pdf_files)} regolamenti PDF su GitHub.")

    total_indexed = 0
    for pdf in pdf_files:
        name = pdf["name"]
        url = pdf["download_url"]
        sha = pdf["sha"]

        if solr.is_file_up_to_date(sha):
            print(f"[SKIP] {name} già aggiornato (sha={sha[:7]}).")
            continue

        pdf_resp = requests.get(url, timeout=config.solr_timeout * 2)
        pdf_resp.raise_for_status()

        raw_text = processor.extract_text_from_pdf_bytes(pdf_resp.content)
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