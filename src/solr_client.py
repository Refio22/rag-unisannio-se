import json
from dataclasses import dataclass
from typing import List, Optional
import requests
from src.config import RAGConfig
from src.document_processor import ArticleChunk


@dataclass
class RetrievedDocument:
    doc_id: str
    title: str
    content: str
    score: float


class SolrClient:
    """Client HTTP persistente per l'indicizzazione e il retrieval vettoriale su Apache Solr."""

    def __init__(self, config: RAGConfig, session: Optional[requests.Session] = None):
        self.config = config
        self.session = session or requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    def is_file_up_to_date(self, file_sha: str) -> bool:
        """Verifica se esiste già su Solr un documento indicizzato con lo stesso file_sha."""
        params = {"q": f'file_sha:"{file_sha}"', "rows": 1, "wt": "json"}
        try:
            response = self.session.get(
                self.config.solr_select_url, params=params, timeout=self.config.solr_timeout
            )
            response.raise_for_status()
            num_found = response.json().get("response", {}).get("numFound", 0)
            return num_found > 0
        except requests.RequestException:
            return False

    def delete_by_source_file(self, source_file: str) -> None:
        """Rimuove i vecchi articoli di un regolamento prima di re-indicizzare una nuova versione."""
        payload = {"delete": {"query": f'id:"{source_file}*"'}}
        try:
            self.session.post(
                f"{self.config.solr_base_url}/update?commit=true",
                json=payload,
                timeout=self.config.solr_timeout,
            )
        except requests.RequestException:
            pass

    def index_chunks_batch(
        self, chunks: List[ArticleChunk], embeddings: List[List[float]]
    ) -> int:
        """Indicizza tutti gli articoli di un PDF in un'unica chiamata HTTP batch."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Il numero di chunk deve corrispondere al numero di embedding.")

        payload = [
            {
                "id": chunk.doc_id,
                "title": [chunk.title],
                "content": chunk.content,
                "embedding_vector": vector,
                "file_sha": chunk.file_sha,
            }
            for chunk, vector in zip(chunks, embeddings)
        ]

        response = self.session.post(
            self.config.solr_update_url,
            json=payload,
            timeout=self.config.solr_timeout * 3,
        )
        response.raise_for_status()
        return len(payload)

    def search_knn(
        self, query_embedding: List[float], top_k: Optional[int] = None
    ) -> List[RetrievedDocument]:
        """Esegue ricerca semantica k-NN su Apache Solr."""
        k = top_k or self.config.top_k
        params = {
            "q": f"{{!knn f=embedding_vector topK={k}}}{json.dumps(query_embedding)}",
            "fl": "id,title,content,score",
        }
        response = self.session.post(
            self.config.solr_query_url,
            json={"params": params},
            timeout=self.config.solr_timeout,
        )
        response.raise_for_status()
        docs = response.json().get("response", {}).get("docs", [])

        results: List[RetrievedDocument] = []
        for doc in docs:
            raw_title = doc.get("title", "")
            title = raw_title[0] if isinstance(raw_title, list) and raw_title else str(raw_title)
            results.append(
                RetrievedDocument(
                    doc_id=doc.get("id", "unknown"),
                    title=title,
                    content=doc.get("content", ""),
                    score=float(doc.get("score", 0.0)),
                )
            )
        return results
