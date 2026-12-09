from unittest.mock import MagicMock
import pytest
import requests
from src.config import RAGConfig
from src.document_processor import ArticleChunk, DocumentProcessor
from src.llm_generator import OllamaGenerator
from src.rag_pipeline import RAGPipeline
from src.solr_client import RetrievedDocument, SolrClient


# ==============================================================================
# 1. UNIT TESTING: DocumentProcessor (Parsing, Regex, Data Quality)
# ==============================================================================
class TestDocumentProcessor:
    def setup_method(self):
        self.processor = DocumentProcessor()

    def test_normalize_base_id_removes_year_and_delimiters(self):
        raw_name = "Regolamento_Ingegneria-Informatica_24-25.pdf"
        assert self.processor.normalize_base_id(raw_name) == "Regolamento Ingegneria Informatica"

    def test_parse_articles_splits_correctly(self):
        sample_text = (
            "Intestazione del documento universitario\n"
            "ARTICOLO 1 - Obiettivi formativi\n"
            "Il corso forma ingegneri informatici.\n"
            "ARTICOLO 2 - Prova finale\n"
            "Lo studente discute un elaborato di 3 CFU."
        )
        chunks = self.processor.parse_articles(
            sample_text, "Regolamento_Ingegneria-Informatica_24-25.pdf", "sha123"
        )
        assert len(chunks) == 2
        assert chunks[0].doc_id == "Regolamento Ingegneria Informatica 1"
        assert chunks[0].title == "ARTICOLO 1 - Obiettivi formativi"
        assert chunks[0].embedding_text == "Ingegneria Informatica. Obiettivi formativi"
        assert chunks[1].doc_id == "Regolamento Ingegneria Informatica 2"

    def test_parse_articles_handles_empty_or_invalid_text(self):
        assert self.processor.parse_articles("", "test.pdf", "sha") == []
        assert self.processor.parse_articles("Testo senza articoli", "test.pdf", "sha") == []

    def test_extract_pdf_bytes_raises_on_empty_input(self):
        with pytest.raises(ValueError):
            self.processor.extract_text_from_pdf_bytes(b"")


# ==============================================================================
# 2. BLACK-BOX CATEGORY PARTITION TESTING: RAGPipeline.ask()
# Categorie:
#   (Q) Query: [Q1: Vuota/Error, Q2: Specifica (score >= 0.82), Q3: Fuori Dominio (score < 0.82)]
#   (S) Stato Solr: [S1: Documenti trovati, S2: Nessun documento (0 docs)]
#   (O) Stato Ollama: [O1: Attivo, O2: Timeout/Errore HTTP]
# ==============================================================================
class TestRAGPipelineCategoryPartition:
    def setup_method(self):
        self.config = RAGConfig(similarity_threshold=0.82)
        self.mock_embedder = MagicMock()
        self.mock_embedder.encode_query.return_value = [0.1] * 768
        self.mock_solr = MagicMock()
        self.mock_generator = MagicMock()
        self.pipeline = RAGPipeline(
            self.config, self.mock_embedder, self.mock_solr, self.mock_generator
        )

    def test_frame_Q1_empty_query_raises_error(self):
        """[Error] Query vuota o solo spazi -> solleva ValueError senza chiamare Solr/Ollama."""
        with pytest.raises(ValueError):
            self.pipeline.ask("   ")
        self.mock_solr.search_knn.assert_not_called()

    def test_frame_Q2_S1_O1_valid_in_domain_query(self):
        """Query valida con score sopra soglia e Ollama attivo -> risposta generata + fonti."""
        self.mock_solr.search_knn.return_value = [
            RetrievedDocument(
                doc_id="Regolamento Ingegneria Informatica 8",
                title="ARTICOLO 8 - Prova finale",
                content="Servono almeno 177 CFU più 3 CFU di prova finale.",
                score=0.93,
            )
        ]
        self.mock_generator.generate.return_value = "Servono 177 CFU più 3 CFU per la prova finale."

        res = self.pipeline.ask("Quanti CFU servono per la prova finale?")
        assert res.abstained is False
        assert res.fallback_triggered is False
        assert "177 CFU" in res.answer
        assert res.sources[0].doc_id == "Regolamento Ingegneria Informatica 8"

    def test_frame_Q3_S1_self_oracle_abstains_on_low_score(self):
        """SelfOracle: score < 0.82 (Fuori Dominio) -> astensione immediata, Ollama NON invocato."""
        self.mock_solr.search_knn.return_value = [
            RetrievedDocument(
                doc_id="Regolamento Ingegneria Informatica 7",
                title="ARTICOLO 7 - Esami",
                content="Testo generico sugli esami.",
                score=0.77,
            )
        ]

        res = self.pipeline.ask("Quante volte posso ripetere un esame non superato?")
        assert res.abstained is True
        assert res.generation_time_sec == 0.0
        self.mock_generator.generate.assert_not_called()

    def test_frame_Q2_S2_empty_solr_index(self):
        """Solr restituisce 0 documenti -> astensione pulita senza crash."""
        self.mock_solr.search_knn.return_value = []
        res = self.pipeline.ask("Domanda su indice vuoto")
        assert res.abstained is True
        assert res.top_score == 0.0

    def test_frame_Q2_S1_O2_graceful_degradation_on_ollama_timeout(self):
        """SOA QoS / Fault Tolerance: Ollama in timeout -> fallback sull'estratto Solr."""
        self.mock_solr.search_knn.return_value = [
            RetrievedDocument(
                doc_id="Regolamento Ingegneria Informatica 8",
                title="ARTICOLO 8 - Prova finale",
                content="Testo originale dell'articolo 8.",
                score=0.91,
            )
        ]
        self.mock_generator.generate.side_effect = requests.Timeout("Read timed out")

        res = self.pipeline.ask("Cosa sai dirmi sulla prova finale?")
        assert res.abstained is False
        assert res.fallback_triggered is True
        assert "Testo originale dell'articolo 8." in res.answer


# ==============================================================================
# 3. UNIT TESTING CON MOCK: SolrClient & OllamaGenerator
# ==============================================================================
class TestSolrClientUnit:
    def setup_method(self):
        self.config = RAGConfig()
        self.mock_session = MagicMock()
        self.client = SolrClient(self.config, session=self.mock_session)

    def test_is_file_up_to_date_returns_true_when_found(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": {"numFound": 1}}
        self.mock_session.get.return_value = mock_resp
        assert self.client.is_file_up_to_date("abc123") is True

    def test_index_chunks_batch_raises_on_length_mismatch(self):
        chunk = ArticleChunk("id1", "T1", "Contenuto", "emb", "sha", "file.pdf")
        with pytest.raises(ValueError):
            self.client.index_chunks_batch([chunk], [])

    def test_search_knn_parses_solr_documents(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "response": {
                "docs": [
                    {
                        "id": "Regolamento Ingegneria Informatica 8",
                        "title": ["ARTICOLO 8 - Prova finale"],
                        "content": "Testo prova finale",
                        "score": 0.93,
                    }
                ]
            }
        }
        self.mock_session.post.return_value = mock_resp
        results = self.client.search_knn([0.1] * 768, top_k=1)
        assert len(results) == 1
        assert results[0].doc_id == "Regolamento Ingegneria Informatica 8"
        assert results[0].score == 0.93


class TestOllamaGeneratorUnit:
    def setup_method(self):
        self.config = RAGConfig()
        self.mock_session = MagicMock()
        self.generator = OllamaGenerator(self.config, session=self.mock_session)

    def test_generate_returns_cleaned_answer(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "  Risposta generata correttamente.  "}
        self.mock_session.post.return_value = mock_resp
        ans = self.generator.generate("Domanda?", "Contesto.")
        assert ans == "Risposta generata correttamente."

    def test_generate_raises_on_empty_response(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "   "}
        self.mock_session.post.return_value = mock_resp
        with pytest.raises(RuntimeError):
            self.generator.generate("Domanda?", "Contesto.")
