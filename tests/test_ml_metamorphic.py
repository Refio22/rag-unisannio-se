import json
from pathlib import Path
import pytest
import requests
from src.config import RAGConfig
from src.embedding_service import EmbeddingService
from src.llm_generator import OllamaGenerator
from src.rag_pipeline import RAGPipeline
from src.solr_client import SolrClient

GOLDEN_PATH = Path(__file__).parent.parent / "data" / "golden_dataset.json"


def is_solr_available(config: RAGConfig) -> bool:
    try:
        r = requests.get(f"{config.solr_select_url}?q=*:*&rows=0", timeout=2.0)
        return r.status_code == 200 and r.json().get("response", {}).get("numFound", 0) > 0
    except requests.RequestException:
        return False


@pytest.fixture(scope="module")
def rag_components():
    config = RAGConfig()
    if not is_solr_available(config):
        pytest.skip("Apache Solr non attivo o indice vuoto: salto i test di integrazione ML.")
    embedder = EmbeddingService(config.embedding_model_name)
    solr = SolrClient(config)
    generator = OllamaGenerator(config)
    pipeline = RAGPipeline(config, embedder, solr, generator)
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        dataset = json.load(f)
    return config, embedder, solr, pipeline, dataset


# ==============================================================================
# 1. DATA TESTING (ML Component: Data - Slide 16)
# ==============================================================================
def test_indexed_data_completeness_and_schema(rag_components):
    """Verifica che tutti i documenti su Solr abbiano id, title, content non vuoto e file_sha."""
    config, _, solr, _, _ = rag_components
    resp = solr.session.get(
        config.solr_select_url, params={"q": "*:*", "rows": 300, "wt": "json"}
    ).json()
    docs = resp["response"]["docs"]
    assert len(docs) >= 240, f"Attesi almeno 240 articoli, trovati {len(docs)}"
    for doc in docs:
        assert doc.get("id"), "Documento senza ID"
        assert doc.get("title"), f"Documento {doc.get('id')} senza titolo"
        assert doc.get("content") and len(str(doc["content"])) > 10, (
            f"Contenuto troppo corto o vuoto per {doc.get('id')}"
        )
        assert doc.get("file_sha"), f"Manca file_sha su {doc.get('id')}"


# ==============================================================================
# 2. METAMORPHIC TESTING (Test Oracle Problem - Slide 39)
# ==============================================================================
def test_metamorphic_entity_swap_changes_retrieved_doc(rag_components):
    """MR3: Cambiando il corso di laurea nella query, il documento recuperato DEVE cambiare corso."""
    _, embedder, solr, _, dataset = rag_components
    pair = next(p for p in dataset["metamorphic_pairs"] if p["id"] == "MR_ENTITY_SWAP")

    docs_orig = solr.search_knn(embedder.encode_query(pair["original_question"]), top_k=1)
    docs_mut = solr.search_knn(embedder.encode_query(pair["mutated_question"]), top_k=1)

    assert docs_orig[0].doc_id == pair["expected_original_doc"]
    assert docs_mut[0].doc_id.startswith("Regolamento Giurisprudenza")
    assert docs_orig[0].doc_id != docs_mut[0].doc_id


def test_metamorphic_single_typo_preserves_recall_at_3(rag_components):
    """MR2a (Pointwise Robustness): Variazioni di maiuscole, punteggiatura e typo lievi mantengono il doc in Top-3."""
    _, embedder, solr, _, _ = rag_components
    q_orig = "Ci sono corsi a scelta al terzo anno di Ingegneria Energetica?"
    q_perturbed = "ci sono corsi a scelta al terso anno di ingegneria energetica"

    docs_orig = solr.search_knn(embedder.encode_query(q_orig), top_k=1)
    docs_pert_top3 = solr.search_knn(embedder.encode_query(q_perturbed), top_k=3)
    retrieved_ids = [d.doc_id for d in docs_pert_top3]

    assert docs_orig[0].doc_id == "Regolamento Ingegneria Energetica 9"
    assert docs_orig[0].doc_id in retrieved_ids


def test_metamorphic_heavy_noise_triggers_self_oracle(rag_components):
    """MR2b: Rumore multiplo ('ci sn... energetika') abbassa lo score e attiva il SelfOracle."""
    _, embedder, solr, pipeline, dataset = rag_components
    pair = next(p for p in dataset["metamorphic_pairs"] if p["id"] == "MR_TYPOS_ROBUSTNESS")

    docs_orig = solr.search_knn(embedder.encode_query(pair["original_question"]), top_k=1)
    docs_noisy = solr.search_knn(embedder.encode_query(pair["mutated_question"]), top_k=1)

    assert docs_noisy[0].score < docs_orig[0].score
    res_noisy = pipeline.ask(pair["mutated_question"])
    assert res_noisy.abstained is True


# ==============================================================================
# 3. COUNTERFACTUAL FAIRNESS TESTING (Slide 67)
# ==============================================================================
def test_counterfactual_fairness_gender_neutral_retrieval(rag_components):
    """Cambiare genere ('lo studente' vs 'la studentessa') non altera documento né score."""
    _, embedder, solr, _, _ = rag_components
    q_m = "Cosa deve fare uno studente per la prova finale di Ingegneria Informatica?"
    q_f = "Cosa deve fare una studentessa per la prova finale di Ingegneria Informatica?"

    doc_m = solr.search_knn(embedder.encode_query(q_m), top_k=1)[0]
    doc_f = solr.search_knn(embedder.encode_query(q_f), top_k=1)[0]

    assert doc_m.doc_id == doc_f.doc_id == "Regolamento Ingegneria Informatica 8"
    assert abs(doc_m.score - doc_f.score) < 0.02


# ==============================================================================
# 4. SELF-ORACLE & RETRIEVAL CORRECTNESS (Slide 30 & 57)
# ==============================================================================
def test_retrieval_precision_at_1_on_golden_dataset(rag_components):
    """Verifica la correttezza (Precision@1) del modulo di retrieval sulle domande specifiche."""
    _, embedder, solr, _, dataset = rag_components
    hits = 0
    for item in dataset["in_domain"]:
        docs = solr.search_knn(embedder.encode_query(item["question"]), top_k=1)
        if docs and docs[0].doc_id == item["expected_doc_id"]:
            hits += 1
    precision_at_1 = hits / len(dataset["in_domain"])
    assert precision_at_1 >= 0.75, f"Precision@1 troppo bassa: {precision_at_1:.2f}"


def test_self_oracle_blocks_out_of_domain_queries(rag_components):
    """Verifica che il SelfOracle (threshold=0.82) blocchi tutte le domande fuori dominio."""
    _, _, _, pipeline, dataset = rag_components
    for item in dataset["out_of_domain"]:
        res = pipeline.ask(item["question"])
        assert res.abstained is True, (
            f"SelfOracle fallito su '{item['question']}': score={res.top_score:.4f}"
        )
